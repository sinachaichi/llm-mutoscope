import { describe, expect, it } from "vitest";
import { dot, layerNorm } from "./math";
import {
  alibiSlopes, auxLoss, lossAtBudget, beamSearch, bestNForBudget, causalMask, chinchillaOptimal, countTrue, entropy, fullMask,
  greedyDecode, jointProb, kvBytes, majorityCorrect, maskAndRenormalise, moeOutput, reachBack, rmsNorm, rope,
  ropeScoreAtDistance, route, softmaxT, sumInOrder, routingDynamics, TOY_LM, topK, topP, trainFlops, windowGlobalMask, windowMask,
} from "./llm";

const sum = (a: number[]) => a.reduce((s, x) => s + x, 0);

describe("scaling", () => {
  it("compute-optimal point satisfies D = 20 N and C = 6 N D", () => {
    for (const C of [1e20, 5.76e23, 1e26]) {
      const { N, D } = chinchillaOptimal(C);
      expect(D / N).toBeCloseTo(20, 9);
      expect(trainFlops(N, D) / C).toBeCloseTo(1, 12);
    }
  });
  it("is consistent with the published Chinchilla row: 67B parameters, 1.5T tokens, about 5.8e23 FLOPs", () => {
    expect(trainFlops(67e9, 1.5e12) / 5.76e23).toBeGreaterThan(0.9);
    expect(trainFlops(67e9, 1.5e12) / 5.76e23).toBeLessThan(1.1);
  });
  it("the fitted loss is minimised at a size that grows with the budget, and the valley is flat around the 20x rule", () => {
    const a = bestNForBudget(1e21), b = bestNForBudget(1e24);
    expect(b.N).toBeGreaterThan(a.N);
    for (const C of [1e21, 1e23, 1e25]) {
      const best = bestNForBudget(C), rule = chinchillaOptimal(C);
      expect(lossAtBudget(C, rule.N) - best.loss).toBeGreaterThanOrEqual(0);
      expect(lossAtBudget(C, rule.N) - best.loss).toBeLessThan(0.02);
    }
  });
});

describe("mixture of experts", () => {
  it("top-k routing keeps k experts and renormalises their weights to 1", () => {
    const r = route([2, 0.5, 1, -1], 2);
    expect(r.chosen).toEqual([0, 2]);
    expect(sum(r.weights)).toBeCloseTo(1, 12);
  });
  it("the sparse output is the weighted sum of the chosen experts only", () => {
    const experts = [(x: number[]) => x.map((v) => v * 2), (x: number[]) => x.map((v) => v + 1), (x: number[]) => x.map(() => 100)];
    const r = route([3, 1, -5], 2);
    const y = moeOutput([1, 2], r, experts);
    [0, 1].forEach((d) => expect(y[d]).toBeCloseTo(r.weights[0] * experts[0]([1, 2])[d] + r.weights[1] * experts[1]([1, 2])[d], 12));
  });
  it("auxiliary loss is alpha when routing is balanced and alpha*N when it fully collapses", () => {
    const N = 4;
    const balanced = Array.from({ length: 8 }, (_, t) => Array.from({ length: N }, (_, i) => (i === t % N ? 0.7 : 0.1)));
    expect(auxLoss(balanced).loss).toBeCloseTo(1, 12);
    const collapsed = Array.from({ length: 8 }, () => [1, 0, 0, 0]);
    expect(auxLoss(collapsed, 0.01).loss).toBeCloseTo(0.01 * N, 12);
  });
});

describe("position encodings", () => {
  const q = [0.3, -1.2, 0.8, 0.5, 2, -0.7, 0.1, 0.9], k = [1.1, 0.4, -0.6, 0.2, -0.3, 0.8, 1.5, -1];
  it("rotation keeps the vector length", () => {
    expect(Math.hypot(...rope(q, 13))).toBeCloseTo(Math.hypot(...q), 12);
  });
  it("the RoPE score between a rotated query and key depends only on the distance", () => {
    for (const dist of [0, 1, 5, 40]) {
      const ref = dot(rope(q, 0), rope(k, dist));
      for (const m of [3, 17, 100]) expect(dot(rope(q, m), rope(k, m + dist))).toBeCloseTo(ref, 9);
    }
  });
  it("the score at distance 0 is the maximum, and far away it is much smaller", () => {
    expect(ropeScoreAtDistance(0, 64)).toBeCloseTo(1, 12);
    expect(Math.max(...[200, 400, 800, 1600].map((r) => Math.abs(ropeScoreAtDistance(r, 64))))).toBeLessThan(0.4);
  });
  it("ALiBi slopes form a geometric sequence", () => {
    const s = alibiSlopes(8);
    expect(s[0]).toBeCloseTo(0.5, 12);
    for (let i = 1; i < 8; i++) expect(s[i] / s[i - 1]).toBeCloseTo(0.5, 12);
  });
});

describe("attention variants", () => {
  it("counts allowed pairs", () => {
    expect(countTrue(fullMask(6))).toBe(36);
    expect(countTrue(causalMask(6))).toBe(21);
    expect(countTrue(windowMask(6, 3))).toBe(1 + 2 + 3 + 3 + 3 + 3);
  });
  it("global positions are seen by everyone and see everyone", () => {
    const m = windowGlobalMask(8, 2, [0]);
    expect(m[0].every(Boolean)).toBe(true);
    expect(m.every((row) => row[0])).toBe(true);
    expect(m[5][2]).toBe(false);
  });
  it("stacked sliding windows reach layers*(w-1) tokens back", () => {
    expect(reachBack(1, 3)).toBe(2);
    expect(reachBack(4, 3)).toBe(8);
    // verify by composing masks: token 7 after 2 layers of width 3 (causal) reaches back 4 positions
    const m = windowMask(10, 3);
    const reach = (i: number, layers: number) => {
      let set = new Set([i]);
      for (let l = 0; l < layers; l++) set = new Set([...set].flatMap((a) => m[a].flatMap((v, j) => (v ? [j] : []))));
      return Math.min(...set);
    };
    expect(7 - reach(7, 2)).toBe(reachBack(2, 3));
  });
  it("key-value memory scales with the number of key/value heads", () => {
    const base = { layers: 32, dHead: 128, tokens: 8192, bytes: 2 };
    const mha = kvBytes({ ...base, kvHeads: 32 }), gqa = kvBytes({ ...base, kvHeads: 8 }), mqa = kvBytes({ ...base, kvHeads: 1 });
    expect(mha).toBe(2 * 32 * 32 * 128 * 8192 * 2);
    expect(mha / gqa).toBe(4);
    expect(mha / mqa).toBe(32);
  });
});

describe("normalisation", () => {
  it("RMSNorm equals LayerNorm when the mean is zero, and differs otherwise", () => {
    const x = [1, -1, 2, -2];
    rmsNorm(x).forEach((v, i) => expect(v).toBeCloseTo(layerNorm(x)[i], 4));
    const y = [3, 4, 5, 8];
    expect(rmsNorm(y)[0]).not.toBeCloseTo(layerNorm(y)[0], 2);
  });
  it("RMSNorm output has root-mean-square 1", () => {
    expect(Math.sqrt(sum(rmsNorm([3, 4, 5, 8]).map((v) => v * v)) / 4)).toBeCloseTo(1, 5);
  });
});

describe("decoding", () => {
  const logits = [2, 1, 0.5, -1];
  it("temperature 1 is the plain softmax; low T sharpens, high T flattens", () => {
    expect(sum(softmaxT(logits, 1))).toBeCloseTo(1, 12);
    expect(softmaxT(logits, 0.1)[0]).toBeGreaterThan(0.99);
    expect(entropy(softmaxT(logits, 10))).toBeGreaterThan(entropy(softmaxT(logits, 1)));
    expect(entropy(softmaxT(logits, 0.5))).toBeLessThan(entropy(softmaxT(logits, 1)));
  });
  it("top-k and top-p keep the best tokens and renormalise", () => {
    const p = [0.5, 0.25, 0.15, 0.1];
    expect(topK(p, 2)).toEqual([0.5 / 0.75, 0.25 / 0.75, 0, 0]);
    const tp = topP(p, 0.8); // 0.5 + 0.25 = 0.75 < 0.8, so the third token is needed
    expect(tp.filter((x) => x > 0).length).toBe(3);
    expect(sum(tp)).toBeCloseTo(1, 12);
  });
  it("beam search finds a sequence with a higher joint probability than greedy decoding", () => {
    const g = greedyDecode(TOY_LM), b = beamSearch(TOY_LM, 2).best;
    expect(jointProb(b)).toBeGreaterThan(jointProb(g));
    expect(g.tokens.join(" ")).toBe("[BOS] a cute teddy bear is reading . [EOS]");
    expect(b.tokens.join(" ")).toBe("[BOS] the teddy bear . [EOS]");
    expect(beamSearch(TOY_LM, 1).best.tokens).toEqual(g.tokens);
  });
  it("the toy model is a valid distribution everywhere", () => {
    for (const row of Object.values(TOY_LM)) expect(sum(row.map((x) => x[1]))).toBeCloseTo(1, 12);
  });
  it("floating-point addition depends on the order", () => {
    expect(sumInOrder([1e16, 1, -1e16])).toBe(0);
    expect(sumInOrder([1e16, -1e16, 1])).toBe(1);
  });
  it("guided decoding zeroes forbidden tokens and renormalises", () => {
    const out = maskAndRenormalise([0.4, 0.3, 0.2, 0.1], [false, true, false, true]);
    [0, 0.75, 0, 0.25].forEach((v, i) => expect(out[i]).toBeCloseTo(v, 12));
  });
});

describe("self-consistency", () => {
  it("majority vote of k samples", () => {
    expect(majorityCorrect(0.6, 1)).toBeCloseTo(0.6, 12);
    expect(majorityCorrect(0.6, 3)).toBeCloseTo(0.6 ** 3 + 3 * 0.6 ** 2 * 0.4, 12);
    expect(majorityCorrect(0.6, 11)).toBeGreaterThan(majorityCorrect(0.6, 3));
    expect(majorityCorrect(0.4, 11)).toBeLessThan(0.4);
  });
});

describe("routing collapse (stylised)", () => {
  it("without a balancing push one expert ends up taking most tokens; with it the load stays spread", () => {
    for (const seed of [5, 9]) {
      const base = { N: 4, T: 64, steps: 150, gain: 3, eta: 0.1, seed };
      const free = routingDynamics({ ...base, lambda: 0 }), bal = routingDynamics({ ...base, lambda: 1 });
      expect(Math.max(...free[free.length - 1])).toBeGreaterThan(0.85);
      expect(Math.max(...bal[bal.length - 1])).toBeLessThan(0.5);
    }
  });
});
