/** Small, testable computations behind the AI Agents lessons. */

/** Cuts a word list into chunks of `size` words; neighbours share `overlap` words. */
export function chunk<T>(words: T[], size: number, overlap: number): T[][] {
  const step = Math.max(1, size - overlap);
  const out: T[][] = [];
  for (let i = 0; i < words.length; i += step) {
    out.push(words.slice(i, i + size));
    if (i + size >= words.length) break;
  }
  return out;
}

export const words = (s: string): string[] => s.toLowerCase().match(/[a-z]+/g) ?? [];

/** Okapi BM25 score of every document for the query. */
export function bm25(query: string, docs: string[], k1 = 1.2, b = 0.75): number[] {
  const toks = docs.map(words);
  const avg = toks.reduce((s, d) => s + d.length, 0) / docs.length;
  return toks.map((d) =>
    [...new Set(words(query))].reduce((score, q) => {
      const n = toks.filter((x) => x.includes(q)).length;
      const f = d.filter((x) => x === q).length;
      const idf = Math.log((docs.length - n + 0.5) / (n + 0.5) + 1);
      return score + (idf * f * (k1 + 1)) / (f + k1 * (1 - b + (b * d.length) / avg));
    }, 0),
  );
}

/** Weighted mix of two score lists, each first divided by its largest value. */
export function hybrid(semantic: number[], keyword: number[], alpha: number): number[] {
  const norm = (a: number[]) => { const m = Math.max(...a) || 1; return a.map((v) => v / m); };
  const s = norm(semantic), k = norm(keyword);
  return s.map((v, i) => alpha * v + (1 - alpha) * k[i]);
}

/** Retrieval metrics for a ranking given as relevance flags, best rank first. */
export function retrievalMetrics(rel: boolean[], k: number) {
  const top = rel.slice(0, k);
  const hits = top.filter(Boolean).length;
  const total = rel.filter(Boolean).length;
  const dcg = (a: boolean[]) => a.reduce((s, r, i) => s + (r ? 1 / Math.log2(i + 2) : 0), 0);
  const ideal = dcg([...rel].sort((a, b) => Number(b) - Number(a)).slice(0, k));
  const first = top.indexOf(true);
  return {
    precision: hits / k,
    recall: total ? hits / total : 0,
    rr: first < 0 ? 0 : 1 / (first + 1),
    ndcg: ideal ? dcg(top) / ideal : 0,
  };
}

/** Number of connectors: one per (app, tool) pair, or one per app plus one per tool with a shared protocol. */
export const connectors = (apps: number, tools: number) => ({ direct: apps * tools, shared: apps + tools });

export interface PromptPart { name: string; tokens: number; same: boolean }

/** A provider can reuse only the unchanged start of a prompt. Cost is in "new input tokens". */
export function promptCost(parts: PromptPart[], discount: number) {
  let cached = 0;
  for (const p of parts) { if (!p.same) break; cached += p.tokens; }
  const total = parts.reduce((s, p) => s + p.tokens, 0);
  return { cached, total, cost: total - cached + cached / discount };
}

export interface Message { kind: "goal" | "talk" | "tool"; tokens: number }
export type Strategy = "none" | "deletion" | "window" | "summary";

/**
 * Which messages stay in the context. Deletion drops old tool outputs, the sliding window keeps
 * only the newest messages, summarization replaces all but the newest `keep` by one short note.
 */
export function compact(msgs: Message[], strategy: Strategy, keep: number, note = 300) {
  const cut = Math.max(0, msgs.length - keep);
  const kept = msgs.map((m, i) => {
    if (strategy === "none" || i >= cut) return true;
    return strategy === "deletion" ? m.kind !== "tool" : false;
  });
  const extra = strategy === "summary" && cut > 0 ? note : 0;
  return { kept, note: extra, tokens: msgs.reduce((s, m, i) => s + (kept[i] ? m.tokens : 0), extra) };
}
