import { initModel, type Config } from "./nn";

/** Shared vocabulary for the lessons' toy encoder-decoder: the example "A cute teddy bear is reading." -> French. */
export const VOCAB = ["[PAD]", "[BOS]", "[EOS]", "A", "cute", "teddy bear", "is", "reading", ".", "Un", "ours en peluche", "mignon", "lit"];
export const idOf = (w: string) => {
  const i = VOCAB.indexOf(w);
  if (i < 0) throw new Error("unknown token " + w);
  return i;
};
export const DEMO_CFG: Config = { V: VOCAB.length, dModel: 8, h: 2, dFF: 16, N: 2 };
/** Random, untrained weights. Shapes and computations are real; the numbers carry no linguistic meaning. */
export const demoModel = initModel(DEMO_CFG, 11);
export const SRC_WORDS = ["A", "cute", "teddy bear", "is", "reading", "."];
export const TGT_WORDS = ["Un", "ours en peluche", "mignon", "lit", "."];
