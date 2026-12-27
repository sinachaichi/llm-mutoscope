/**
 * Byte-pair encoding (Sennrich et al., 2016) over a word-frequency corpus.
 * Words get an end-of-word marker "_" so merges cannot cross word boundaries.
 */
export type Pair = [string, string];
export interface Merge {
  pair: Pair;
  count: number;
}
export type Corpus = Map<string, number>; // word (space separated symbols) -> frequency

export function buildCorpus(text: string): Corpus {
  const c: Corpus = new Map();
  for (const w of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    const key = [...w, "_"].join(" ");
    c.set(key, (c.get(key) ?? 0) + 1);
  }
  return c;
}

export function pairCounts(corpus: Corpus): Map<string, number> {
  const counts = new Map<string, number>();
  for (const [word, freq] of corpus) {
    const s = word.split(" ");
    for (let i = 0; i < s.length - 1; i++) {
      const k = s[i] + "\u0000" + s[i + 1];
      counts.set(k, (counts.get(k) ?? 0) + freq);
    }
  }
  return counts;
}

export function mergePair(corpus: Corpus, [a, b]: Pair): Corpus {
  const out: Corpus = new Map();
  for (const [word, freq] of corpus) {
    const s = word.split(" ");
    const r: string[] = [];
    for (let i = 0; i < s.length; i++) {
      if (i < s.length - 1 && s[i] === a && s[i + 1] === b) {
        r.push(a + b);
        i++;
      } else r.push(s[i]);
    }
    const key = r.join(" ");
    out.set(key, (out.get(key) ?? 0) + freq);
  }
  return out;
}

/** Most frequent pair; ties broken by first occurrence order for determinism. */
export function bestPair(corpus: Corpus): Merge | null {
  let best: Merge | null = null;
  for (const [k, count] of pairCounts(corpus)) {
    if (!best || count > best.count) {
      const [a, b] = k.split("\u0000");
      best = { pair: [a, b], count };
    }
  }
  return best && best.count >= 1 ? best : null;
}

export function learn(text: string, maxMerges: number) {
  let corpus = buildCorpus(text);
  const states: Corpus[] = [corpus];
  const merges: Merge[] = [];
  for (let i = 0; i < maxMerges; i++) {
    const m = bestPair(corpus);
    if (!m) break;
    merges.push(m);
    corpus = mergePair(corpus, m.pair);
    states.push(corpus);
  }
  return { states, merges };
}

/** Vocabulary after k merges: every base symbol plus one new token per merge. */
export function vocabSize(text: string, k: number): number {
  const base = new Set<string>();
  for (const word of buildCorpus(text).keys()) word.split(" ").forEach((x) => base.add(x));
  return base.size + k;
}

/** Apply learned merges in order to tokenize a new word. */
export function encodeWord(word: string, merges: Merge[]): string[] {
  let s = [...word.toLowerCase(), "_"];
  for (const { pair: [a, b] } of merges) {
    const r: string[] = [];
    for (let i = 0; i < s.length; i++) {
      if (i < s.length - 1 && s[i] === a && s[i + 1] === b) {
        r.push(a + b);
        i++;
      } else r.push(s[i]);
    }
    s = r;
  }
  return s;
}
