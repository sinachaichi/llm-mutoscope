/** Small, testable computations behind the Diffusion LLMs lessons. */

/** Fixed standard normal noise, so the same seed always gives the same picture. */
export function gaussian(n: number, seed = 7): number[] {
  let s = seed >>> 0;
  const rand = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) + 0.5) / 4294967296;
  return Array.from({ length: n }, () => Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand()));
}

/** DDPM jump to any noise level: sqrt(abar) * x0 + sqrt(1 - abar) * eps. */
export const noisy = (x0: number[], eps: number[], abar: number) => x0.map((v, i) => Math.sqrt(abar) * v + Math.sqrt(1 - abar) * eps[i]);

/** Index of the vocabulary vector closest to the point. */
export function nearest(point: number[], vocab: number[][]) {
  const d = vocab.map((v) => v.reduce((s, x, i) => s + (x - point[i]) ** 2, 0));
  return d.indexOf(Math.min(...d));
}

/**
 * Masked diffusion at noise level t in [0, 1]: token i is masked once t passes its own draw u[i],
 * so it is masked with probability t and never comes back as t grows.
 */
export const maskAt = (u: number[], t: number) => u.map((x) => x < t);

/** Block diffusion: a position reads its own block and all earlier blocks. */
export const blockMask = (n: number, block: number) =>
  Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => Math.floor(j / block) <= Math.floor(i / block)));
