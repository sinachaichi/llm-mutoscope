import { describe, expect, it } from "vitest";
import {
  advantages, bestFit, bitsPerByte, concatChunk, crossEntropy, dpoLoss, expectation, frobenius, groupTraining, kl,
  klOptimum, loraParams, lowRank, packStats, pairLoss, preferProb, resample, trainReward,
} from "./train";

describe("pretraining", () => {
  it("cross entropy and bits per byte", () => {
    expect(crossEntropy([0.5, 0.5])).toBeCloseTo(Math.LN2);
    // same probability for the whole text, different token counts -> same bits per byte
    const a = bitsPerByte(crossEntropy([0.25, 0.25]), 2, 8);
    const b = bitsPerByte(crossEntropy([0.5, 0.5, 0.5, 0.5]), 4, 8);
    expect(a).toBeCloseTo(b);
    expect(a).toBeCloseTo(0.5);
  });
});

describe("packing", () => {
  const lens = [5, 7, 3, 6, 2, 4];
  it("concat-and-chunk has no padding except the tail, but cuts documents", () => {
    const rows = concatChunk(lens, 10);
    expect(rows.length).toBe(3);
    expect(packStats(rows, 10)).toEqual({ padding: 3, cut: 2 });
  });
  it("best fit never cuts and keeps every document", () => {
    const rows = bestFit(lens, 10);
    expect(packStats(rows, 10).cut).toBe(0);
    expect(rows.flat().reduce((s, x) => s + x.len, 0)).toBe(27);
  });
});

describe("collapse", () => {
  it("lost tokens never come back", () => {
    const h = resample([0.6, 0.25, 0.1, 0.03, 0.02], 40, 30, 3);
    for (let j = 0; j < 5; j++) {
      const gone = h.findIndex((p) => p[j] === 0);
      if (gone >= 0) expect(h.slice(gone).every((p) => p[j] === 0)).toBe(true);
    }
    expect(h[30].filter((x) => x > 0).length).toBeLessThan(5);
  });
});

describe("LoRA", () => {
  it("counts parameters and recovers a low-rank matrix", () => {
    expect(loraParams(4096, 4096, 8)).toBe(65536);
    const m = [[1, 2, 3], [2, 4, 6], [1, 0, 1]]; // rank 2
    const err = (r: number) => frobenius(lowRank(m, r).map((row, i) => row.map((x, j) => x - m[i][j])));
    expect(err(1)).toBeGreaterThan(0.5);
    expect(err(2)).toBeLessThan(1e-6);
  });
});

describe("preferences", () => {
  it("Bradley-Terry", () => {
    expect(preferProb(1, 1)).toBe(0.5);
    expect(preferProb(2, 0) + preferProb(0, 2)).toBeCloseTo(1);
    expect(pairLoss(3, 0)).toBeLessThan(pairLoss(0, 0));
  });
  it("reward model learns the preferred feature", () => {
    const { w, losses } = trainReward([{ win: [1, 0], lose: [0, 1] }, { win: [1, 1], lose: [0, 1] }], 0.5, 100);
    expect(w[0]).toBeGreaterThan(0);
    expect(losses[100]).toBeLessThan(losses[0]);
  });
  it("KL-regularised optimum beats nearby policies", () => {
    const ref = [0.5, 0.3, 0.2], r = [0, 1, 2], beta = 0.7;
    const best = klOptimum(ref, r, beta);
    const J = (p: number[]) => expectation(p, r) - beta * kl(p, ref);
    for (const q of [[0.3, 0.3, 0.4], [0.2, 0.3, 0.5], ref, [best[0] + 0.02, best[1] - 0.02, best[2]]]) expect(J(best)).toBeGreaterThanOrEqual(J(q));
  });
  it("DPO loss starts at log 2 and falls when the winner gains", () => {
    expect(dpoLoss(0.1, 0.1, 0.1, 0.1, 1)).toBeCloseTo(Math.LN2);
    expect(dpoLoss(0.2, 0.1, 0.05, 0.1, 1)).toBeLessThan(Math.LN2);
  });
});

describe("reasoning", () => {
  it("advantages are centred; uniform groups give no signal", () => {
    expect(advantages([1, 0, 0, 1])).toEqual([1, -1, -1, 1]);
    expect(advantages([1, 1, 1])).toEqual([0, 0, 0]);
  });
  it("group training raises the chance of a correct answer", () => {
    const { history } = groupTraining([1, 0.5, 0, 0], [false, false, true, false], { group: 8, steps: 60, lr: 0.3, seed: 2 });
    expect(history[0][2]).toBeLessThan(0.25);
    expect(history[60][2]).toBeGreaterThan(0.8);
  });
});
