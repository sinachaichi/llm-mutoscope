import { describe, expect, it } from "vitest";
import { attention, positionalEncoding, dot, type Mat } from "./math";
import {
  countModel, crossEntropy, dropout, forward, initMHA, initModel, mha, mhaParamCount, mulberry32, paramCount,
  randMat, rnnGradientNorms, smoothTarget, softmaxJacobianNorm, spectralNorm, ffn, initFFN, embed, encoderLayer,
} from "./nn";
import { W2V_IDS, W2V_SEED, W2V_WORDS, W2V_GROUPS } from "./w2vDemo";
import { cbowExample, epoch, gradients, initW2V, makePairs, meanLoss, pairLoss } from "./w2v";

const tiny = { V: 11, dModel: 8, h: 2, dFF: 16, N: 2 };

describe("attention masks", () => {
  it("key mask gives pad keys weight 0 and leaves real rows equal to the unpadded result", () => {
    const rnd = mulberry32(3);
    const X = randMat(5, 4, rnd);
    const padded = attention(X, X, X, false, [true, true, true, false, false]);
    const plain = attention(X.slice(0, 3), X.slice(0, 3), X.slice(0, 3));
    for (let i = 0; i < 3; i++) {
      expect(padded.weights[i][3]).toBe(0);
      expect(padded.weights[i][4]).toBe(0);
      padded.output[i].forEach((v, j) => expect(v).toBeCloseTo(plain.output[i][j]));
    }
  });
});

describe("positional encoding", () => {
  it("dot product PE(p)·PE(p+k) depends only on the offset k", () => {
    const d = 32;
    for (const k of [1, 3, 10]) {
      const base = dot(positionalEncoding(0, d), positionalEncoding(k, d));
      for (const p of [5, 17, 60]) expect(dot(positionalEncoding(p, d), positionalEncoding(p + k, d))).toBeCloseTo(base, 9);
    }
  });
  it("PE(p+k) is a fixed rotation of PE(p) in each (sin,cos) pair", () => {
    const d = 16, p = 7, k = 5;
    const a = positionalEncoding(p, d), b = positionalEncoding(p + k, d);
    for (let i = 0; i < d; i += 2) {
      const w = 1 / Math.pow(10000, i / d); // angular frequency of pair i/2
      const [s, c] = [a[i], a[i + 1]];
      expect(b[i]).toBeCloseTo(s * Math.cos(w * k) + c * Math.sin(w * k), 9);
      expect(b[i + 1]).toBeCloseTo(c * Math.cos(w * k) - s * Math.sin(w * k), 9);
    }
  });
});

describe("transformer blocks", () => {
  it("multi-head attention: output is n x d_model and concat is n x (h d_v)", () => {
    const rnd = mulberry32(1);
    const p = initMHA(8, 2, rnd);
    const X = randMat(5, 8, rnd);
    const r = mha(X, X, p);
    expect([r.out.length, r.out[0].length]).toEqual([5, 8]);
    expect([r.concat.length, r.concat[0].length]).toEqual([5, 8]);
    expect(r.heads).toHaveLength(2);
  });
  it("multi-head has the same parameter count as one full-width head (4 d^2)", () => {
    expect(mhaParamCount(512, 8)).toBe(4 * 512 * 512);
    expect(mhaParamCount(512, 1)).toBe(4 * 512 * 512);
  });
  it("FFN is position-wise: each row is processed independently", () => {
    const rnd = mulberry32(2);
    const p = initFFN(8, 16, rnd);
    const X = randMat(4, 8, rnd);
    const all = ffn(X, p);
    X.forEach((row, i) => ffn([row], p)[0].forEach((v, j) => expect(v).toBeCloseTo(all[i][j])));
  });
  it("encoder without positional encoding is permutation-equivariant (it sees a bag of tokens)", () => {
    const m = initModel(tiny, 5);
    const ids = [1, 4, 7, 2];
    const perm = [2, 0, 3, 1];
    const a = encoderLayer(embed(m, ids, false), m.enc[0]).out;
    const b = encoderLayer(embed(m, perm.map((i) => ids[i]), false), m.enc[0]).out;
    perm.forEach((src, i) => b[i].forEach((v, j) => expect(v).toBeCloseTo(a[src][j], 9)));
  });
  it("with positional encoding the same permutation changes the outputs", () => {
    const m = initModel(tiny, 5);
    const ids = [1, 4, 7, 2];
    const perm = [2, 0, 3, 1];
    const a = encoderLayer(embed(m, ids, true), m.enc[0]).out;
    const b = encoderLayer(embed(m, perm.map((i) => ids[i]), true), m.enc[0]).out;
    const diff = b[0].reduce((s, v, j) => s + Math.abs(v - a[perm[0]][j]), 0);
    expect(diff).toBeGreaterThan(1e-3);
  });
});

describe("full encoder-decoder forward pass", () => {
  const m = initModel(tiny, 9);
  const src = [1, 2, 3, 4, 5], tgt = [0, 6, 7, 8];
  const r = forward(m, src, tgt);
  it("has the expected shapes and valid probabilities", () => {
    expect(r.encOut.length).toBe(5);
    expect(r.logits.length).toBe(4);
    expect(r.logits[0].length).toBe(tiny.V);
    r.probs.forEach((row) => expect(row.reduce((a, b) => a + b)).toBeCloseTo(1));
  });
  it("decoder is causal: changing a later target token does not change earlier outputs", () => {
    const r2 = forward(m, src, [0, 6, 7, 10]);
    for (let i = 0; i < 3; i++) r.logits[i].forEach((v, j) => expect(r2.logits[i][j]).toBeCloseTo(v, 9));
    expect(r2.logits[3].some((v, j) => Math.abs(v - r.logits[3][j]) > 1e-6)).toBe(true);
  });
  it("source tokens are visible to every target position via cross-attention", () => {
    const r2 = forward(m, [1, 2, 3, 4, 9], tgt);
    expect(r2.logits[0].some((v, j) => Math.abs(v - r.logits[0][j]) > 1e-6)).toBe(true);
  });
  it("parameter formula equals the number of weights actually allocated", () => {
    expect(paramCount(tiny).total).toBe(countModel(m));
  });
  it("base config from the paper: attention 4d^2, FFN holds 2/3 of the non-embedding weights of an encoder layer", () => {
    const p = paramCount({ V: 37000, dModel: 512, h: 8, dFF: 2048, N: 6 });
    expect(p.attn).toBe(1048576);
    expect(p.ffn / (p.attn + p.ffn)).toBeGreaterThan(0.66);
    expect(p.total).toBeGreaterThan(62e6);
    expect(p.total).toBeLessThan(64e6);
  });
});

describe("training details", () => {
  it("dropout keeps the expectation", () => {
    const rnd = mulberry32(4);
    const x = new Array(20000).fill(1);
    const y = dropout(x, 0.1, rnd);
    expect(y.reduce((a, b) => a + b) / y.length).toBeCloseTo(1, 1);
    expect(y.filter((v) => v === 0).length / y.length).toBeCloseTo(0.1, 1);
  });
  it("label smoothing sums to 1 and bounds the loss away from 0", () => {
    const q = smoothTarget(10, 3, 0.1);
    expect(q.reduce((a, b) => a + b)).toBeCloseTo(1);
    expect(q[3]).toBeCloseTo(0.9 + 0.01);
    const perfect = new Array(10).fill(1e-9); perfect[3] = 1 - 9e-9;
    expect(crossEntropy([...new Array(10).fill(0).map((_, i) => (i === 3 ? 1 : 0))], perfect)).toBeLessThan(1e-6);
    expect(crossEntropy(q, perfect)).toBeGreaterThan(1); // a perfectly confident model is penalised
  });
});

describe("RNN gradients and softmax saturation", () => {
  it("spectral norm of a diagonal matrix is its largest |entry|", () => {
    expect(spectralNorm([[3, 0], [0, -1]])).toBeCloseTo(3, 6);
  });
  it("with spectral norm s<1 the influence of the past is bounded by s^k", () => {
    const g = rnnGradientNorms(40, 0.5, 1);
    g.forEach((v, i) => expect(v).toBeLessThanOrEqual(Math.pow(0.5, i + 1) + 1e-9));
    expect(g[29]).toBeLessThan(1e-8);
  });
  it("softmax Jacobian vanishes when softmax saturates", () => {
    expect(softmaxJacobianNorm([0, 0, 0, 0])).toBeGreaterThan(0.2);
    expect(softmaxJacobianNorm([40, 0, 0, 0])).toBeLessThan(1e-10);
  });
});

describe("word2vec (skip-gram, full softmax)", () => {
  const sents = [[0, 1, 2], [0, 3, 2], [4, 1, 5], [4, 3, 5]];
  it("pair generation", () => {
    expect(makePairs([[0, 1, 2]], 1)).toEqual([[0, 1], [1, 0], [1, 2], [2, 1]]);
    expect(cbowExample([5, 6, 7, 8], 1, 1)).toEqual({ context: [5, 7], center: 6 });
    expect(cbowExample([5, 6, 7, 8], 0, 2)).toEqual({ context: [6, 7], center: 5 });
  });
  it("analytic gradients match finite differences", () => {
    const m = initW2V(6, 3, 7);
    const { dWout, dh } = gradients(m, 1, 2);
    const eps = 1e-6;
    for (const [a, k] of [[0, 2], [1, 0], [2, 5]]) {
      m.Wout[a][k] += eps; const lp = pairLoss(m, 1, 2);
      m.Wout[a][k] -= 2 * eps; const lm = pairLoss(m, 1, 2);
      m.Wout[a][k] += eps;
      expect((lp - lm) / (2 * eps)).toBeCloseTo(dWout[a][k], 5);
    }
    for (let a = 0; a < 3; a++) {
      m.Win[1][a] += eps; const lp = pairLoss(m, 1, 2);
      m.Win[1][a] -= 2 * eps; const lm = pairLoss(m, 1, 2);
      m.Win[1][a] += eps;
      expect((lp - lm) / (2 * eps)).toBeCloseTo(dh[a], 5);
    }
  });
  it("training reduces the loss", () => {
    const m = initW2V(6, 2, 3);
    const pairs = makePairs(sents, 1);
    const rnd = mulberry32(1);
    const before = meanLoss(m, pairs);
    for (let e = 0; e < 200; e++) epoch(m, pairs, 0.05, rnd);
    expect(meanLoss(m, pairs)).toBeLessThan(before * 0.7);
  });
});

describe("word2vec demo corpus", () => {
  it("words that share contexts end up closer than words that do not (d=2, 60 epochs)", () => {
    const m = initW2V(W2V_WORDS.length, 2, W2V_SEED);
    const pairs = makePairs(W2V_IDS, 2);
    const rnd = mulberry32(W2V_SEED);
    for (let e = 0; e < 60; e++) epoch(m, pairs, 0.02, rnd);
    const dist = (a: string, b: string) => Math.hypot(...m.Win[W2V_WORDS.indexOf(a)].map((x, i) => x - m.Win[W2V_WORDS.indexOf(b)][i]));
    const within: number[] = [], across: number[] = [];
    for (const a of W2V_WORDS) for (const b of W2V_WORDS) {
      if (a >= b || W2V_GROUPS[a] > 2 || W2V_GROUPS[b] > 2) continue;
      (W2V_GROUPS[a] === W2V_GROUPS[b] ? within : across).push(dist(a, b));
    }
    expect(Math.max(...within)).toBeLessThan(Math.min(...across));
  });
});

export type { Mat };
