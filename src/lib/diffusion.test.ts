import { describe, expect, it } from "vitest";
import { blockMask, gaussian, maskAt, nearest, noisy } from "./diffusion";

describe("diffusion", () => {
  it("draws repeatable noise with mean near 0 and variance near 1", () => {
    const g = gaussian(4000);
    expect(g).toEqual(gaussian(4000));
    const mean = g.reduce((a, b) => a + b, 0) / g.length;
    expect(Math.abs(mean)).toBeLessThan(0.1);
    expect(g.reduce((a, b) => a + (b - mean) ** 2, 0) / g.length).toBeCloseTo(1, 1);
  });
  it("goes from clean to pure noise", () => {
    expect(noisy([1, -1], [0.5, 0.5], 1)).toEqual([1, -1]);
    expect(noisy([1, -1], [0.5, 0.5], 0)).toEqual([0.5, 0.5]);
  });
  it("rounds to the nearest vector", () => {
    expect(nearest([0.9, 0.1], [[0, 0], [1, 0], [0, 1]])).toBe(1);
  });
  it("masks more as t grows and never unmasks", () => {
    const u = [0.1, 0.5, 0.9];
    expect(maskAt(u, 0)).toEqual([false, false, false]);
    expect(maskAt(u, 0.6)).toEqual([true, true, false]);
    expect(maskAt(u, 1)).toEqual([true, true, true]);
  });
  it("lets blocks read only the past and themselves", () => {
    expect(blockMask(4, 2)[0]).toEqual([true, true, false, false]);
    expect(blockMask(4, 2)[2]).toEqual([true, true, true, true]);
    expect(blockMask(3, 1)[0]).toEqual([true, false, false]);
  });
});
