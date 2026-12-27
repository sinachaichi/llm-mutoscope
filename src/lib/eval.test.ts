import { describe, expect, it } from "vitest";
import { answerValue, bleu, elo, kappa, paretoFront, passAtK, rouge1 } from "./eval";

describe("eval", () => {
  it("kappa removes agreement by chance", () => {
    const y = true, n = false;
    expect(kappa([y, y, n, n], [y, y, n, n]).kappa).toBe(1);
    expect(kappa([y, y, n, n], [y, n, y, n]).kappa).toBeCloseTo(0);
    const r = kappa([y, y, y, y, y, y, y, y, y, n], [y, y, y, y, y, y, y, y, n, y]);
    expect(r.po).toBeCloseTo(0.8);
    expect(r.pe).toBeCloseTo(0.82);
    expect(r.kappa).toBeLessThan(0);
  });
  it("pass@k grows with k", () => {
    expect(passAtK(10, 3, 1)).toBeCloseTo(0.3);
    expect(passAtK(10, 3, 2)).toBeCloseTo(1 - 21 / 45);
    expect(passAtK(10, 3, 8)).toBe(1);
    expect(passAtK(10, 0, 5)).toBe(0);
  });
  it("scores word overlap", () => {
    expect(bleu("a cat sat", "a cat sat")).toBeCloseTo(1);
    expect(bleu("dogs run fast", "a cat sat")).toBe(0);
    expect(rouge1("a cat", "a cat sat")).toBeCloseTo(2 / 3);
  });
  it("moves Elo ratings more for a surprise", () => {
    const win = elo(1000, 600, 1), loss = elo(1000, 600, 0);
    expect(win.expected).toBeCloseTo(10 / 11);
    expect(Math.abs(loss.change)).toBeGreaterThan(win.change);
    expect(win.a + win.b).toBeCloseTo(1600);
  });
  it("values answering only above even odds", () => {
    expect(answerValue(0.5)).toBe(0);
    expect(answerValue(0.2)).toBeLessThan(0);
  });
  it("keeps only undominated items", () => {
    const x = [{ cost: 1, quality: 1 }, { cost: 2, quality: 3 }, { cost: 3, quality: 2 }, { cost: 4, quality: 4 }];
    expect(paretoFront(x)).toEqual([x[0], x[1], x[3]]);
  });
});
