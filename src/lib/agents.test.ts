import { describe, expect, it } from "vitest";
import { bm25, chunk, compact, connectors, hybrid, promptCost, retrievalMetrics, type Message } from "./agents";

describe("agents", () => {
  it("chunks with overlap and covers every word", () => {
    expect(chunk([1, 2, 3, 4, 5, 6, 7], 3, 1)).toEqual([[1, 2, 3], [3, 4, 5], [5, 6, 7]]);
    expect(chunk([1, 2], 5, 2)).toEqual([[1, 2]]);
  });
  it("BM25 ignores documents without query words and rewards rare ones", () => {
    const s = bm25("red bear", ["a red bear", "a bear", "a blue car"]);
    expect(s[0]).toBeGreaterThan(s[1]);
    expect(s[2]).toBe(0);
  });
  it("hybrid goes from keyword to semantic", () => {
    expect(hybrid([1, 0], [0, 2], 1)).toEqual([1, 0]);
    expect(hybrid([1, 0], [0, 2], 0)).toEqual([0, 1]);
  });
  it("computes retrieval metrics", () => {
    const m = retrievalMetrics([false, true, true, false, true], 3);
    expect(m.precision).toBeCloseTo(2 / 3);
    expect(m.recall).toBeCloseTo(2 / 3);
    expect(m.rr).toBeCloseTo(0.5);
    expect(m.ndcg).toBeCloseTo((1 / Math.log2(3) + 0.5) / (1 + 1 / Math.log2(3) + 0.5));
    expect(retrievalMetrics([true, true, false], 2).ndcg).toBeCloseTo(1);
  });
  it("counts connectors", () => {
    expect(connectors(3, 4)).toEqual({ direct: 12, shared: 7 });
  });
  it("caches only the unchanged prefix", () => {
    const fixed = { name: "tools", tokens: 1000, same: true }, fresh = { name: "prompt", tokens: 100, same: false };
    expect(promptCost([fixed, fresh], 10).cost).toBe(200);
    expect(promptCost([fresh, fixed], 10).cost).toBe(1100);
  });
  it("compacts a history", () => {
    const h: Message[] = [{ kind: "goal", tokens: 100 }, { kind: "tool", tokens: 900 }, { kind: "talk", tokens: 50 }, { kind: "tool", tokens: 400 }];
    expect(compact(h, "none", 1).tokens).toBe(1450);
    expect(compact(h, "deletion", 1).tokens).toBe(550);
    expect(compact(h, "window", 2).tokens).toBe(450);
    expect(compact(h, "summary", 2).tokens).toBe(750);
  });
});
