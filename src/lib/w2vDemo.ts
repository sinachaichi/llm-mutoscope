/** Tiny corpus for the live word2vec demo: nouns, verbs and places that are interchangeable inside their group. */
export const W2V_WORDS = ["the", "cat", "dog", "mouse", "sat", "slept", "ran", "on", "mat", "rug", "sofa", "chased"];
const id = (w: string) => W2V_WORDS.indexOf(w);
const animals = ["cat", "dog", "mouse"], verbs = ["sat", "slept", "ran"], places = ["mat", "rug", "sofa"];
export const W2V_GROUPS: Record<string, number> = {
  cat: 0, dog: 0, mouse: 0, sat: 1, slept: 1, ran: 1, mat: 2, rug: 2, sofa: 2, the: 3, on: 3, chased: 4,
};
export const W2V_SENTENCES: string[][] = [];
for (const a of animals) for (const v of verbs) for (const p of places) W2V_SENTENCES.push(["the", a, v, "on", "the", p]);
for (const a of animals) for (const b of animals) if (a !== b) W2V_SENTENCES.push(["the", a, "chased", "the", b]);
export const W2V_IDS = W2V_SENTENCES.map((s) => s.map(id));
export const W2V_SEED = 2;
