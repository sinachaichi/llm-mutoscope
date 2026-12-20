import type { ComponentType } from "react";
import type { L } from "../i18n";
import { l } from "../components/ui";
import { Tokenization } from "./01-tokenization";
import { Embeddings } from "./02-embeddings";
import { Rnn } from "./03-rnn";
import { Attention } from "./04-attention";
import { TransformerArch } from "./05-transformer";
import { EndToEnd } from "./06-end-to-end";

export interface Lesson {
  slug: string;
  title: L;
  summary: L;
  Body: ComponentType;
}
export interface Session {
  id: string;
  num: number;
  date: string;
  title: L;
  topics: L;
  lessons: Lesson[];
}

export const sessions: Session[] = [
  {
    id: "transformers", num: 1, date: "Sep 25",
    title: l("Transformers"),
    topics: l("Tokenization, word representations, RNNs, attention, the Transformer architecture"),
    lessons: [
      { slug: "1", title: l("Tokenization"), summary: l("How text becomes integers: byte-pair encoding."), Body: Tokenization },
      { slug: "2", title: l("Word representations"), summary: l("From one-hot to learned embeddings, and how word2vec learns them."), Body: Embeddings },
      { slug: "3", title: l("RNNs and the road to attention"), summary: l("Recurrent networks, LSTMs, why they break, and where attention came from."), Body: Rnn },
      { slug: "4", title: l("Self-attention"), summary: l("Queries, keys, values and scaled dot-product attention."), Body: Attention },
      { slug: "5", title: l("The Transformer architecture"), summary: l("Encoder, decoder, positional encoding, multi-head attention, residuals, normalisation."), Body: TransformerArch },
      { slug: "6", title: l("End to end"), summary: l("The full pipeline on one example; training versus inference."), Body: EndToEnd },
    ],
  },
  ...[
    [2, "Oct 2", "Large Language Models", "MoE, MHA/MQA/GQA, RoPE, sampling"],
    [3, "Oct 9", "LLM Training", "Pretraining, SFT, LoRA, RLHF/DPO"],
    [4, "Oct 16", "Reinforcement Learning with LLMs", "Policy gradients, PPO, GRPO"],
    [5, "Oct 30", "LLM Systems", "FlashAttention, KV cache, speculative decoding"],
    [6, "Nov 6", "AI Agents", "RAG, tool calling, MCP, coding agents"],
    [7, "Nov 13", "LLM Evaluation", "pass@k, LLM-as-a-judge, benchmarks"],
    [8, "Nov 20", "Diffusion LLMs", "Continuous, discrete and masked diffusion"],
    [9, "Dec 4", "Trending Topics", "Multimodality, ViT, looped Transformers"],
  ].map(([num, date, en, ten]) => ({
    id: `s${num}`, num: num as number, date: date as string, title: l(en as string), topics: l(ten as string), lessons: [] as Lesson[],
  })),
];

export const findLesson = (sid: string, slug: string) => {
  const s = sessions.find((x) => x.id === sid);
  const i = s ? s.lessons.findIndex((x) => x.slug === slug) : -1;
  return s && i >= 0 ? { session: s, lesson: s.lessons[i], index: i } : null;
};
