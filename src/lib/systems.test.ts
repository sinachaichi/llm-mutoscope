import { describe, expect, it } from "vitest";
import { softmax } from "./math";
import { cacheSlots, flashSoftmax, kvBytes, latency, pipelineSchedule, roofline, speculative, trainingMemory } from "./systems";

describe("systems", () => {
  it("streams a softmax-weighted sum exactly, even with huge scores", () => {
    const s = [1, 3, 2], v = [10, -4, 7];
    const exact = softmax(s).reduce((a, p, i) => a + p * v[i], 0);
    expect(flashSoftmax(s, v).at(-1)!.out).toBeCloseTo(exact);
    expect(flashSoftmax([1000, 1001], [0, 1]).at(-1)!.out).toBeCloseTo(Math.E / (1 + Math.E));
  });
  it("shards more of the training state at each ZeRO level", () => {
    expect(trainingMemory(100, 2, 8, 0)).toEqual({ optimizer: 400, gradients: 200, parameters: 200 });
    expect(trainingMemory(100, 2, 8, 3)).toEqual({ optimizer: 50, gradients: 25, parameters: 25 });
    expect(trainingMemory(100, 2, 8, 1).gradients).toBe(200);
  });
  it("matches the pipeline figure with four devices and four micro-batches", () => {
    const s = pipelineSchedule(4, 4);
    expect(s.span).toBe(14);
    expect(s.jobs.find((j) => j.device === 3 && j.batch === 3 && j.pass === "B")!.t).toBe(7);
    for (let d = 0; d < 4; d++) expect(new Set(s.jobs.filter((j) => j.device === d).map((j) => j.t)).size).toBe(8);
    expect(pipelineSchedule(4, 16).utilization).toBeGreaterThan(s.utilization);
  });
  it("caps throughput by bandwidth, then by compute", () => {
    expect(roofline(10, 2000, 5)).toBe(50);
    expect(roofline(1000, 2000, 5)).toBe(2000);
  });
  it("adds up latency", () => {
    expect(latency(1, 100, 11, 0.01, 0.1)).toEqual({ ttft: 2, ttlt: 3 });
  });
  it("wastes less of the cache with blocks", () => {
    const c = cacheSlots([{ prompt: 10, output: 5 }, { prompt: 20, output: 1 }], 100, 16);
    expect(c).toEqual({ used: 36, reserved: 230, paged: 48 });
  });
  it("counts key/value memory", () => {
    expect(kvBytes(2, 4, 8, 10, 2)).toBe(2560);
  });
  it("reproduces the target distribution with speculative sampling", () => {
    const r = speculative([0.5, 0.3, 0.2], [0.2, 0.3, 0.5]);
    r.output.forEach((x, i) => expect(x).toBeCloseTo([0.2, 0.3, 0.5][i]));
    expect(r.acceptRate).toBeCloseTo(0.7);
    expect(speculative([0.4, 0.6], [0.4, 0.6]).acceptRate).toBeCloseTo(1);
  });
});
