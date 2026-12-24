import { describe, expect, it } from "vitest";
import { softmax } from "./math";
import { baselineToy, bestStudent, clippedObjective, forwardKl, reinforceStep, reuseBatch, reverseKl, tokenAdvantages, tokenWeights } from "./rl";

describe("policy gradients", () => {
  it("raises the probability of a rewarded answer and lowers a punished one", () => {
    const z = [0, 0, 0];
    expect(softmax(reinforceStep(z, 1, 1, 0.5))[1]).toBeGreaterThan(1 / 3);
    expect(softmax(reinforceStep(z, 1, -1, 0.5))[1]).toBeLessThan(1 / 3);
  });
  it("reproduces the slide numbers for the baseline example", () => {
    const none = baselineToy(101, 100, 0), base = baselineToy(101, 100, 100.5);
    expect([none.gGood, none.gBad]).toEqual([50.5, -50]);
    expect([base.gGood, base.gBad]).toEqual([0.25, 0.25]);
    expect(base.mean).toBeCloseTo(none.mean);
    expect(base.variance).toBeLessThan(none.variance);
  });
});

describe("PPO", () => {
  it("computes token advantages from values", () => {
    const a = tokenAdvantages(0.5, [0.6, 0.7, 0.95, 1]);
    expect(a[2]).toBeCloseTo(0.25);
    expect(a.reduce((s, x) => s + x, 0)).toBeCloseTo(0.5);
  });
  it("is flat beyond the clip range on the side the advantage pushes to", () => {
    expect(clippedObjective(2, 1, 0.2)).toBeCloseTo(1.2);
    expect(clippedObjective(0.5, 1, 0.2)).toBeCloseTo(0.5);
    expect(clippedObjective(0.5, -1, 0.2)).toBeCloseTo(-0.8);
    expect(clippedObjective(1.5, -1, 0.2)).toBeCloseTo(-1.5);
  });
  it("stops the probability from running away when one batch is reused", () => {
    const free = reuseBatch(0.2, 1, null, 40, 0.3), clipped = reuseBatch(0.2, 1, 0.2, 40, 0.3);
    expect(free.at(-1)!).toBeGreaterThan(0.6);
    expect(clipped.at(-1)!).toBeLessThan(0.2 * 1.2 + 0.06);
  });
});

describe("GRPO length weights", () => {
  it("gives tokens of long answers less weight only in plain GRPO", () => {
    const [a, b] = tokenWeights([10, 100], "grpo");
    expect(a).toBeGreaterThan(b);
    for (const rule of ["drgrpo", "dapo"] as const) {
      const [c, d] = tokenWeights([10, 100], rule);
      expect(c).toBe(d);
    }
  });
});

describe("reverse KL", () => {
  it("picks one mode while forward KL spreads over both", () => {
    const f = bestStudent(forwardKl), r = bestStudent(reverseKl);
    expect(f.width).toBeGreaterThan(r.width * 2);
    expect(Math.abs(r.mean - 5)).toBeLessThanOrEqual(0.5);
  });
});
