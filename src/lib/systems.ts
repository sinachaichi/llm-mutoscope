/** Memory per GPU in GB for training, with the first `zero` of [optimizer, gradients, parameters] sharded over n GPUs. */
export function trainingMemory(paramsB: number, bytes: number, n: number, zero: 0 | 1 | 2 | 3) {
  const weights = paramsB * bytes;
  // Adam keeps two extra numbers per parameter (same precision assumed).
  const parts = { optimizer: 2 * weights, gradients: weights, parameters: weights };
  return {
    optimizer: parts.optimizer / (zero >= 1 ? n : 1),
    gradients: parts.gradients / (zero >= 2 ? n : 1),
    parameters: parts.parameters / (zero >= 3 ? n : 1),
  };
}

/** softmax(s) . v computed one element at a time, as FlashAttention does. */
export function flashSoftmax(s: number[], v: number[]) {
  let m = -Infinity, n = 0, d = 0;
  return s.map((x, t) => {
    const next = Math.max(m, x);
    const alpha = t === 0 ? 0 : Math.exp(m - next);
    const w = Math.exp(x - next);
    n = alpha * n + w * v[t];
    d = alpha * d + w;
    m = next;
    return { m, alpha, n, d, out: n / d };
  });
}

/** Pipeline schedule: time slot of each forward and backward pass for every device and micro-batch. */
export function pipelineSchedule(devices: number, batches: number) {
  const jobs: { device: number; batch: number; t: number; pass: "F" | "B" }[] = [];
  for (let d = 0; d < devices; d++) {
    for (let b = 0; b < batches; b++) {
      jobs.push({ device: d, batch: b, t: d + b, pass: "F" });
      jobs.push({ device: d, batch: b, t: batches + devices - 1 + (devices - 1 - d) + (batches - 1 - b), pass: "B" });
    }
  }
  const span = Math.max(...jobs.map((j) => j.t)) + 1;
  return { jobs, span, utilization: (2 * batches) / span };
}

export const roofline = (intensity: number, peak: number, bandwidth: number) => Math.min(peak, intensity * bandwidth);

/** Request latency in seconds. */
export const latency = (queue: number, prompt: number, output: number, prefillPerToken: number, tpot: number) => {
  const ttft = queue + prompt * prefillPerToken;
  return { ttft, ttlt: ttft + (output - 1) * tpot };
};

export interface Request { prompt: number; output: number }

/** Token slots taken in a KV cache: reserving the maximum output versus allocating blocks on demand. */
export function cacheSlots(reqs: Request[], maxOutput: number, block: number) {
  const used = reqs.reduce((s, r) => s + r.prompt + r.output, 0);
  const reserved = reqs.reduce((s, r) => s + r.prompt + maxOutput, 0);
  const paged = reqs.reduce((s, r) => s + Math.ceil((r.prompt + r.output) / block) * block, 0);
  return { used, reserved, paged };
}

/** Bytes of keys and values: 2 vectors per key/value head, per layer, per token. */
export const kvBytes = (layers: number, kvHeads: number, headDim: number, tokens: number, bytes = 2) =>
  2 * layers * kvHeads * headDim * tokens * bytes;

/** Latent attention stores one short vector per layer and token. */
export const latentBytes = (layers: number, latentDim: number, tokens: number, bytes = 2) => layers * latentDim * tokens * bytes;

/** Exact behaviour of speculative sampling for one position, given draft D and target T. */
export function speculative(draft: number[], target: number[]) {
  const accepted = draft.map((d, i) => Math.min(d, target[i]));
  const acceptRate = accepted.reduce((a, b) => a + b, 0);
  const excess = target.map((t, i) => Math.max(0, t - draft[i]));
  const z = excess.reduce((a, b) => a + b, 0);
  const rejected = excess.map((e) => (z > 0 ? (1 - acceptRate) * (e / z) : 0));
  return { accepted, rejected, acceptRate, output: accepted.map((a, i) => a + rejected[i]) };
}
