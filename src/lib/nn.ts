/**
 * Building blocks of the original encoder-decoder Transformer (Vaswani et al., 2017),
 * written for clarity, not speed. Post-LN layout as in the paper: LayerNorm(x + Sublayer(x)).
 * Everything the lessons display about shapes, parameters and behaviour comes from here.
 */
import {
  attention, layerNorm, matmul, positionalEncoding, softmax, transpose,
  type AttentionResult, type Mat, type Vec,
} from "./math";

/* ---------- randomness (seeded, so the page is reproducible) ---------- */
export function mulberry32(a: number) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export const gaussian = (rnd: () => number) => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
export const randMat = (r: number, c: number, rnd: () => number, scale = 1): Mat =>
  Array.from({ length: r }, () => Array.from({ length: c }, () => gaussian(rnd) * scale));
export const zeros = (r: number, c: number): Mat => Array.from({ length: r }, () => new Array(c).fill(0));

/* ---------- small matrix helpers ---------- */
export const add = (A: Mat, B: Mat): Mat => A.map((r, i) => r.map((x, j) => x + B[i][j]));
export const addBias = (A: Mat, b: Vec): Mat => A.map((r) => r.map((x, j) => x + b[j]));
export const relu = (A: Mat): Mat => A.map((r) => r.map((x) => Math.max(0, x)));
export const hcat = (ms: Mat[]): Mat => ms[0].map((_, i) => ms[0].length ? ms.flatMap((m) => m[i]) : []);
export const lnRows = (A: Mat): Mat => A.map((r) => layerNorm(r));
export const shape = (A: Mat): [number, number] => [A.length, A[0]?.length ?? 0];
export const countEntries = (...ms: (Mat | Vec)[]) => ms.reduce((s, m) => s + (Array.isArray(m[0]) ? (m as Mat).length * (m as Mat)[0].length : (m as Vec).length), 0);

/* ---------- multi-head attention ---------- */
export interface MHAParams { Wq: Mat[]; Wk: Mat[]; Wv: Mat[]; Wo: Mat } // per head: d_model x d_k ; Wo: (h*d_v) x d_model
export function initMHA(dModel: number, h: number, rnd: () => number): MHAParams {
  const dk = dModel / h, s = 1 / Math.sqrt(dModel);
  const mk = () => Array.from({ length: h }, () => randMat(dModel, dk, rnd, s));
  return { Wq: mk(), Wk: mk(), Wv: mk(), Wo: randMat(h * dk, dModel, rnd, 1 / Math.sqrt(h * dk)) };
}
export interface MHAResult { out: Mat; concat: Mat; heads: AttentionResult[] }
/** Queries come from xq; keys and values from xkv (self-attention: xq === xkv; cross-attention: xkv = encoder output). */
export function mha(xq: Mat, xkv: Mat, p: MHAParams, causal = false, keyMask?: boolean[]): MHAResult {
  const heads = p.Wq.map((_, i) => attention(matmul(xq, p.Wq[i]), matmul(xkv, p.Wk[i]), matmul(xkv, p.Wv[i]), causal, keyMask));
  const concat = hcat(heads.map((h) => h.output));
  return { out: matmul(concat, p.Wo), concat, heads };
}
export const mhaParamCount = (dModel: number, h: number) => h * 3 * dModel * (dModel / h) + dModel * dModel; // = 4 d^2

/* ---------- position-wise feed-forward network ---------- */
export interface FFNParams { W1: Mat; b1: Vec; W2: Mat; b2: Vec }
export function initFFN(dModel: number, dFF: number, rnd: () => number): FFNParams {
  return { W1: randMat(dModel, dFF, rnd, 1 / Math.sqrt(dModel)), b1: new Array(dFF).fill(0), W2: randMat(dFF, dModel, rnd, 1 / Math.sqrt(dFF)), b2: new Array(dModel).fill(0) };
}
/** FFN(x) = max(0, x W1 + b1) W2 + b2, applied to every row (position) independently. */
export const ffn = (x: Mat, p: FFNParams): Mat => addBias(matmul(relu(addBias(matmul(x, p.W1), p.b1)), p.W2), p.b2);

/* ---------- layers ---------- */
export interface EncLayer { attn: MHAParams; ffn: FFNParams }
export interface DecLayer { self: MHAParams; cross: MHAParams; ffn: FFNParams }
export function encoderLayer(x: Mat, p: EncLayer, keyMask?: boolean[]) {
  const a = mha(x, x, p.attn, false, keyMask);
  const x1 = lnRows(add(x, a.out));
  const f = ffn(x1, p.ffn);
  return { out: lnRows(add(x1, f)), attn: a, afterAttn: x1, ffnOut: f };
}
export function decoderLayer(y: Mat, enc: Mat, p: DecLayer, srcMask?: boolean[]) {
  const s = mha(y, y, p.self, true);
  const y1 = lnRows(add(y, s.out));
  const c = mha(y1, enc, p.cross, false, srcMask);
  const y2 = lnRows(add(y1, c.out));
  const f = ffn(y2, p.ffn);
  return { out: lnRows(add(y2, f)), self: s, cross: c };
}

/* ---------- a tiny full encoder-decoder with random (untrained) weights ---------- */
export interface Config { V: number; dModel: number; h: number; dFF: number; N: number }
export interface Model { cfg: Config; E: Mat; enc: EncLayer[]; dec: DecLayer[] }
export function initModel(cfg: Config, seed: number): Model {
  const rnd = mulberry32(seed);
  return {
    cfg,
    E: randMat(cfg.V, cfg.dModel, rnd, 1 / Math.sqrt(cfg.dModel)),
    enc: Array.from({ length: cfg.N }, () => ({ attn: initMHA(cfg.dModel, cfg.h, rnd), ffn: initFFN(cfg.dModel, cfg.dFF, rnd) })),
    dec: Array.from({ length: cfg.N }, () => ({ self: initMHA(cfg.dModel, cfg.h, rnd), cross: initMHA(cfg.dModel, cfg.h, rnd), ffn: initFFN(cfg.dModel, cfg.dFF, rnd) })),
  };
}
/** Token ids -> sqrt(d_model) * E[ids] (+ sinusoidal positions). */
export function embed(m: Model, ids: number[], usePE = true): Mat {
  const d = m.cfg.dModel;
  return ids.map((id, pos) => {
    const pe = usePE ? positionalEncoding(pos, d) : new Array(d).fill(0);
    return m.E[id].map((v, j) => v * Math.sqrt(d) + pe[j]);
  });
}
export interface Trace { name: string; shape: [number, number] }
export function forward(m: Model, src: number[], tgt: number[], opts: { pe?: boolean; srcMask?: boolean[] } = {}) {
  const usePE = opts.pe ?? true;
  const trace: Trace[] = [];
  const log = (name: string, A: Mat) => trace.push({ name, shape: shape(A) });
  let x = embed(m, src, usePE); log("encoder input (embed*sqrt(d)+PE)", x);
  const encAttn: AttentionResult[][] = [];
  for (const l of m.enc) { const r = encoderLayer(x, l, opts.srcMask); x = r.out; encAttn.push(r.attn.heads); }
  const encOut = x; log("encoder output", encOut);
  let y = embed(m, tgt, usePE); log("decoder input (embed*sqrt(d)+PE)", y);
  const decSelf: AttentionResult[][] = [], decCross: AttentionResult[][] = [];
  for (const l of m.dec) { const r = decoderLayer(y, encOut, l, opts.srcMask); y = r.out; decSelf.push(r.self.heads); decCross.push(r.cross.heads); }
  log("decoder output", y);
  const logits = matmul(y, transpose(m.E)); log("logits (decoder out x E^T, tied weights)", logits);
  const probs = logits.map(softmax); log("probabilities (softmax over V)", probs);
  return { encOut, decOut: y, logits, probs, trace, encAttn, decSelf, decCross };
}

/* ---------- parameter counting (paper layout: no biases in attention, biases in FFN, LN has gamma+beta) ---------- */
export function paramCount(c: Config, tiedEmbeddings = true) {
  const d = c.dModel;
  const attn = 4 * d * d;
  const ffnP = 2 * d * c.dFF + c.dFF + d;
  const ln = 2 * d;
  const encLayer = attn + ffnP + 2 * ln;
  const decLayer = 2 * attn + ffnP + 3 * ln;
  const emb = c.V * d * (tiedEmbeddings ? 1 : 3);
  return { attn, ffn: ffnP, encLayer, decLayer, emb, total: c.N * (encLayer + decLayer) + emb };
}
export function countModel(m: Model) {
  const mhaN = (p: MHAParams) => [...p.Wq, ...p.Wk, ...p.Wv, p.Wo].reduce((s, a) => s + countEntries(a), 0);
  const ffnN = (p: FFNParams) => countEntries(p.W1, p.b1, p.W2, p.b2);
  const d = m.cfg.dModel;
  return countEntries(m.E)
    + m.enc.reduce((s, l) => s + mhaN(l.attn) + ffnN(l.ffn) + 2 * 2 * d, 0)
    + m.dec.reduce((s, l) => s + mhaN(l.self) + mhaN(l.cross) + ffnN(l.ffn) + 3 * 2 * d, 0);
}

/* ---------- training-time details ---------- */
/** Inverted dropout: keep with prob 1-p, scale kept values by 1/(1-p) so the expectation is unchanged. */
export function dropout(x: Vec, p: number, rnd: () => number): Vec {
  return x.map((v) => (rnd() < p ? 0 : v / (1 - p)));
}
/** Label smoothing (Szegedy et al.): q = (1-eps) * onehot + eps / V. */
export function smoothTarget(V: number, y: number, eps: number): Vec {
  return Array.from({ length: V }, (_, k) => (k === y ? 1 - eps : 0) + eps / V);
}
export const crossEntropy = (q: Vec, p: Vec) => -q.reduce((s, qi, i) => s + (qi > 0 ? qi * Math.log(p[i]) : 0), 0);

/* ---------- RNN vanishing gradients (real Jacobian products) ---------- */
/** Spectral norm of a square matrix via power iteration on A^T A. */
export function spectralNorm(A: Mat, iters = 100): number {
  const n = A[0].length;
  let v: Vec = Array.from({ length: n }, (_, i) => 1 + i * 0.01);
  const AtA = matmul(transpose(A), A);
  let lam = 0;
  for (let k = 0; k < iters; k++) {
    const w = AtA.map((r) => r.reduce((s, x, j) => s + x * v[j], 0));
    lam = Math.sqrt(w.reduce((s, x) => s + x * x, 0));
    if (lam === 0) return 0;
    v = w.map((x) => x / lam);
  }
  return Math.sqrt(lam);
}
/**
 * Vanilla RNN h_t = tanh(W h_{t-1} + U x_t). Returns ||d h_T / d h_{T-k}||_2 for k = 1..T-1,
 * i.e. how much a perturbation k steps in the past can still influence the last state.
 * W is rescaled to have spectral norm `s`, so each Jacobian diag(1-h^2) W has norm <= s.
 */
export function rnnGradientNorms(T: number, s: number, seed = 1, hidden = 16): number[] {
  const rnd = mulberry32(seed);
  let W = randMat(hidden, hidden, rnd, 1);
  const sn = spectralNorm(W);
  W = W.map((r) => r.map((x) => (x / sn) * s));
  const U = randMat(hidden, 4, rnd, 0.5);
  let h: Vec = new Array(hidden).fill(0);
  const J: Mat[] = []; // J[t] = d h_t / d h_{t-1}
  for (let t = 0; t < T; t++) {
    const x = Array.from({ length: 4 }, () => gaussian(rnd));
    const pre = W.map((row, i) => row.reduce((a, w, j) => a + w * h[j], 0) + U[i].reduce((a, u, j) => a + u * x[j], 0));
    h = pre.map(Math.tanh);
    J.push(W.map((row, i) => row.map((w) => w * (1 - h[i] * h[i]))));
  }
  const out: number[] = [];
  let P: Mat = J[T - 1];
  out.push(spectralNorm(P));
  for (let k = 2; k < T; k++) { P = matmul(P, J[T - k]); out.push(spectralNorm(P)); }
  return out;
}

/** Frobenius norm of the softmax Jacobian diag(a) - a a^T: how much gradient flows through softmax. */
export function softmaxJacobianNorm(z: Vec): number {
  const a = softmax(z);
  let s = 0;
  for (let i = 0; i < a.length; i++) for (let j = 0; j < a.length; j++) { const v = (i === j ? a[i] : 0) - a[i] * a[j]; s += v * v; }
  return Math.sqrt(s);
}
