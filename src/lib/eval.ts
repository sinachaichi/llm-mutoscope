/** Small, testable computations behind the LLM Evaluation lessons. */
import { words } from "./agents";

/** Cohen's kappa for two raters who give each item a yes or no. */
export function kappa(a: boolean[], b: boolean[]) {
  const n = a.length;
  const po = a.filter((x, i) => x === b[i]).length / n;
  const pa = a.filter(Boolean).length / n, pb = b.filter(Boolean).length / n;
  const pe = pa * pb + (1 - pa) * (1 - pb);
  return { po, pe, kappa: pe === 1 ? 1 : (po - pe) / (1 - pe) };
}

/** Pass@k from n samples of which c are correct: 1 - C(n-c, k) / C(n, k). */
export function passAtK(n: number, c: number, k: number) {
  let allWrong = 1;
  for (let i = 0; i < k; i++) allWrong *= Math.max(0, n - c - i) / (n - i);
  return 1 - allWrong;
}

const grams = (t: string[], n: number) => t.slice(n - 1).map((_, i) => t.slice(i, i + n).join(" "));

/** Matches of predicted n-grams, each counted at most as often as the reference has it. */
function matches(pred: string[], ref: string[]) {
  const left = new Map<string, number>();
  ref.forEach((g) => left.set(g, (left.get(g) ?? 0) + 1));
  return pred.filter((g) => {
    const c = left.get(g) ?? 0;
    left.set(g, c - 1);
    return c > 0;
  }).length;
}

/** BLEU with one reference and n-grams up to `N`. */
export function bleu(prediction: string, reference: string, N = 2) {
  const p = words(prediction), r = words(reference);
  let logs = 0;
  for (let n = 1; n <= N; n++) {
    const g = grams(p, n);
    const m = matches(g, grams(r, n));
    if (!m) return 0;
    logs += Math.log(m / g.length);
  }
  return Math.min(1, Math.exp(1 - r.length / p.length)) * Math.exp(logs / N);
}

/** ROUGE-1 recall: the share of reference words that appear in the prediction. */
export const rouge1 = (prediction: string, reference: string) => matches(words(prediction), words(reference)) / words(reference).length;

/** One Elo update for A against B. `score` is 1 for a win of A, 0.5 for a tie, 0 for a loss. */
export function elo(ra: number, rb: number, score: number, k = 32) {
  const expected = 1 / (1 + 10 ** ((rb - ra) / 400));
  const change = k * (score - expected);
  return { expected, change, a: ra + change, b: rb - change };
}

/** Expected points of answering when correct gives +1, wrong gives -1 and not answering gives 0. */
export const answerValue = (pCorrect: number) => pCorrect - (1 - pCorrect);

/** Items for which no other item is at least as cheap and at least as good (and better in one). */
export function paretoFront<T extends { cost: number; quality: number }>(items: T[]) {
  return items.filter((a) => !items.some((b) => b.cost <= a.cost && b.quality >= a.quality && (b.cost < a.cost || b.quality > a.quality)));
}
