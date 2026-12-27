import { describe, expect, it } from "vitest";
import { attention, cosine, layerNorm, positionalEncoding, softmax } from "./math";
import { encodeWord, learn, vocabSize } from "./bpe";

describe("math", () => {
  it("softmax sums to 1 and is shift invariant", () => {
    const a = softmax([1, 2, 3]);
    const b = softmax([101, 102, 103]);
    expect(a.reduce((x, y) => x + y)).toBeCloseTo(1);
    a.forEach((v, i) => expect(v).toBeCloseTo(b[i]));
  });
  it("cosine of parallel vectors is 1, orthogonal is 0", () => {
    expect(cosine([1, 2], [2, 4])).toBeCloseTo(1);
    expect(cosine([1, 0], [0, 3])).toBeCloseTo(0);
  });
  it("attention rows sum to 1 and causal mask zeroes the future", () => {
    const Q = [[1, 0], [0, 1], [1, 1]];
    const r = attention(Q, Q, Q, true);
    r.weights.forEach((row) => expect(row.reduce((x, y) => x + y)).toBeCloseTo(1));
    expect(r.weights[0][1]).toBe(0);
    expect(r.weights[0][2]).toBe(0);
    expect(r.weights[1][2]).toBe(0);
    expect(r.weights[0][0]).toBeCloseTo(1);
  });
  it("sinusoidal PE: pos 0 is [0,1,0,1,...] and values lie in [-1,1]", () => {
    const p = positionalEncoding(0, 8);
    expect(p).toEqual([0, 1, 0, 1, 0, 1, 0, 1]);
    positionalEncoding(37, 16).forEach((v) => expect(Math.abs(v)).toBeLessThanOrEqual(1));
  });
  it("PE matches the paper formula", () => {
    const p = positionalEncoding(5, 8);
    expect(p[2]).toBeCloseTo(Math.sin(5 / Math.pow(10000, 2 / 8)));
    expect(p[3]).toBeCloseTo(Math.cos(5 / Math.pow(10000, 2 / 8)));
  });
  it("layerNorm gives zero mean, unit variance", () => {
    const y = layerNorm([1, 2, 3, 4, 10]);
    expect(y.reduce((a, b) => a + b) / 5).toBeCloseTo(0);
    expect(y.reduce((a, b) => a + b * b, 0) / 5).toBeCloseTo(1, 3);
  });
});

describe("bpe", () => {
  it("vocabulary grows by one token per merge", () => {
    const base = vocabSize("low lower", 0);
    expect(base).toBe(6); // l o w e r and the end-of-word marker
    expect(vocabSize("low lower", 3)).toBe(base + 3);
  });

  it("classic low/lower/newest/widest example", () => {
    const text = "low ".repeat(5) + "lower ".repeat(2) + "newest ".repeat(6) + "widest ".repeat(3);
    const { merges } = learn(text, 10);
    // first merge: 'e','s' (9) ties with 's','t' (9); either is valid, count must be 9
    expect(merges[0].count).toBe(9);
    const t = encodeWord("lowest", merges);
    expect(t.join("")).toBe("lowest_");
    expect(t.length).toBeLessThan(7);
  });
  it("encoding is lossless", () => {
    const { merges } = learn("banana bandana banana", 6);
    expect(encodeWord("banana", merges).join("")).toBe("banana_");
  });
});
