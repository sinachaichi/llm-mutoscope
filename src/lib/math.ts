export type Vec = number[];
export type Mat = number[][];

export const dot = (a: Vec, b: Vec) => a.reduce((s, x, i) => s + x * b[i], 0);
export const norm = (a: Vec) => Math.sqrt(dot(a, a));
export const cosine = (a: Vec, b: Vec) => dot(a, b) / (norm(a) * norm(b));

export function softmax(xs: Vec): Vec {
  if (xs.every((x) => x === -Infinity)) return xs.map(() => 0); // fully masked row: no NaN
  const m = Math.max(...xs.filter((x) => x !== -Infinity));
  const es = xs.map((x) => (x === -Infinity ? 0 : Math.exp(x - m)));
  const s = es.reduce((a, b) => a + b, 0);
  return es.map((e) => e / s);
}

export const matmul = (A: Mat, B: Mat): Mat =>
  A.map((row) => B[0].map((_, j) => row.reduce((s, x, k) => s + x * B[k][j], 0)));

export const transpose = (A: Mat): Mat => A[0].map((_, j) => A.map((r) => r[j]));

export interface AttentionResult {
  scores: Mat; // QK^T
  scaled: Mat; // QK^T / sqrt(d_k)
  masked: Mat; // after optional causal mask (-Infinity above diagonal)
  weights: Mat; // row-wise softmax
  output: Mat; // weights V
}

/** Scaled dot-product attention: softmax(QK^T / sqrt(d_k) [+ mask]) V. keyMask[j]=false hides key j (e.g. [PAD]). */
export function attention(Q: Mat, K: Mat, V: Mat, causal = false, keyMask?: boolean[]): AttentionResult {
  const dk = K[0].length;
  const scores = matmul(Q, transpose(K));
  const scaled = scores.map((r) => r.map((x) => x / Math.sqrt(dk)));
  const masked = scaled.map((r, i) => r.map((x, j) => ((causal && j > i) || (keyMask && !keyMask[j]) ? -Infinity : x)));
  const weights = masked.map(softmax);
  const output = matmul(weights, V);
  return { scores, scaled, masked, weights, output };
}

/** Sinusoidal positional encoding from "Attention Is All You Need" (Vaswani et al., 2017). */
export function positionalEncoding(pos: number, dModel: number): Vec {
  const out: Vec = [];
  for (let i = 0; i < dModel; i++) {
    const k = Math.floor(i / 2);
    const angle = pos / Math.pow(10000, (2 * k) / dModel);
    out.push(i % 2 === 0 ? Math.sin(angle) : Math.cos(angle));
  }
  return out;
}

export function layerNorm(x: Vec, eps = 1e-5): Vec {
  const mean = x.reduce((a, b) => a + b, 0) / x.length;
  const v = x.reduce((a, b) => a + (b - mean) ** 2, 0) / x.length;
  return x.map((t) => (t - mean) / Math.sqrt(v + eps));
}

export const fmt = (x: number, d = 2) => (x === -Infinity ? "-inf" : x.toFixed(d));
