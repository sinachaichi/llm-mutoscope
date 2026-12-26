import type { ComponentType } from "react";
import type { L } from "../i18n";
import { l } from "../components/ui";
import { Tokenization } from "./01-tokenization";
import { Embeddings } from "./02-embeddings";
import { Rnn } from "./03-rnn";
import { Attention } from "./04-attention";
import { TransformerArch } from "./05-transformer";
import { EndToEnd } from "./06-end-to-end";
import { Families01 } from "./llms/01-families";
import { Scaling02 } from "./llms/02-scaling";
import { Moe03 } from "./llms/03-moe";
import { Positions04 } from "./llms/04-positions";
import { Efficiency05 } from "./llms/05-efficiency";
import { Decoding06 } from "./llms/06-decoding";
import { Prompting07 } from "./llms/07-prompting";
import { Pretraining01 } from "./training/01-pretraining";
import { Data02 } from "./training/02-data";
import { Sft03 } from "./training/03-sft";
import { Lora04 } from "./training/04-lora";
import { Reward05 } from "./training/05-reward";
import { Alignment06 } from "./training/06-alignment";
import { Reasoning07 } from "./training/07-reasoning";
import { Pipeline08 } from "./training/08-pipeline";
import { Loop01 } from "./rl/01-loop";
import { PolicyGradient02 } from "./rl/02-policy-gradient";
import { Problems03 } from "./rl/03-problems";
import { Advantages04 } from "./rl/04-advantages";
import { Clipping05 } from "./rl/05-clipping";
import { Grpo06 } from "./rl/06-grpo";
import { BlindSpots07 } from "./rl/07-blind-spots";
import { Distill08 } from "./rl/08-distillation";
import { Fit01 } from "./systems/01-fit";
import { Flash02 } from "./systems/02-flash-attention";
import { DataParallel03 } from "./systems/03-data-parallel";
import { ModelParallel04 } from "./systems/04-model-parallel";
import { Latency05 } from "./systems/05-latency";
import { KvCache06 } from "./systems/06-kv-cache";
import { SmallerCache07 } from "./systems/07-smaller-cache";
import { Speculative08 } from "./systems/08-speculative";
import { WhyRag01 } from "./agents/01-rag";
import { Search02 } from "./agents/02-search";
import { Ranking03 } from "./agents/03-ranking";
import { Tools04 } from "./agents/04-tools";
import { Mcp05 } from "./agents/05-mcp";
import { Cost06 } from "./agents/06-cost";
import { Agent07 } from "./agents/07-agent";
import { Coding08 } from "./agents/08-coding";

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
  {
    id: "llms", num: 2, date: "Oct 2",
    title: l("Large Language Models"),
    topics: l("Model families, scaling laws, mixture of experts, RoPE, GQA, decoding, prompting"),
    lessons: [
      { slug: "1", title: l("Model families"), summary: l("Encoder-only, decoder-only and encoder-decoder models, and what each is good at."), Body: Families01 },
      { slug: "2", title: l("Scaling laws"), summary: l("What a language model is, and how to spend a compute budget."), Body: Scaling02 },
      { slug: "3", title: l("Mixture of experts"), summary: l("Routers, sparse experts and keeping them balanced."), Body: Moe03 },
      { slug: "4", title: l("Position information that generalizes"), summary: l("Relative biases and rotary embeddings."), Body: Positions04 },
      { slug: "5", title: l("Cheaper attention, steadier layers"), summary: l("Sliding windows, shared keys and values, pre-norm and RMSNorm."), Body: Efficiency05 },
      { slug: "6", title: l("Choosing the next token"), summary: l("Greedy, beam, sampling, determinism and guided decoding."), Body: Decoding06 },
      { slug: "7", title: l("Context and prompting"), summary: l("Context windows, in-context learning, chain of thought, self-consistency."), Body: Prompting07 },
    ],
  },
  {
    id: "training", num: 3, date: "Oct 9",
    title: l("LLM Training"),
    topics: l("Pretraining, SFT, LoRA, RLHF/DPO, reasoning"),
    lessons: [
      { slug: "1", title: l("Pretraining"), summary: l("Predict the next token, everywhere at once."), Body: Pretraining01 },
      { slug: "2", title: l("Data and long context"), summary: l("What goes in, model collapse, packing, knowledge cutoff."), Body: Data02 },
      { slug: "3", title: l("Supervised fine-tuning"), summary: l("Teaching the model to answer."), Body: Sft03 },
      { slug: "4", title: l("LoRA"), summary: l("Tuning with two thin matrices."), Body: Lora04 },
      { slug: "5", title: l("Reward models"), summary: l("Turning human comparisons into a score."), Body: Reward05 },
      { slug: "6", title: l("RLHF and DPO"), summary: l("Aligning the model with preferences."), Body: Alignment06 },
      { slug: "7", title: l("Reasoning"), summary: l("Verifiable rewards, GRPO and distillation."), Body: Reasoning07 },
      { slug: "8", title: l("A real pipeline"), summary: l("All the stages in one open model."), Body: Pipeline08 },
    ],
  },
  {
    id: "rl", num: 4, date: "Oct 16",
    title: l("Reinforcement Learning with LLMs"),
    topics: l("Policy gradients, PPO, GRPO, on-policy distillation"),
    lessons: [
      { slug: "1", title: l("The RL loop"), summary: l("Policy, action and reward for a language model."), Body: Loop01 },
      { slug: "2", title: l("Policy gradients"), summary: l("The log trick, REINFORCE and reusing a batch."), Body: PolicyGradient02 },
      { slug: "3", title: l("Three problems"), summary: l("Noise, credit and runaway updates."), Body: Problems03 },
      { slug: "4", title: l("PPO: advantages"), summary: l("A value function gives credit token by token."), Body: Advantages04 },
      { slug: "5", title: l("PPO: small steps"), summary: l("Clipping and the KL penalty."), Body: Clipping05 },
      { slug: "6", title: l("GRPO"), summary: l("A group of answers replaces the value model."), Body: Grpo06 },
      { slug: "7", title: l("GRPO's blind spots"), summary: l("Length bias and missing credit."), Body: BlindSpots07 },
      { slug: "8", title: l("On-policy distillation"), summary: l("A teacher grades the student's own tokens."), Body: Distill08 },
    ],
  },
  {
    id: "systems", num: 5, date: "Oct 30",
    title: l("LLM Systems"),
    topics: l("FlashAttention, parallelism, KV cache, speculative decoding"),
    lessons: [
      { slug: "1", title: l("Fit and fast"), summary: l("The GPU, its memories, and why size matters."), Body: Fit01 },
      { slug: "2", title: l("FlashAttention"), summary: l("Exact attention with far fewer memory trips."), Body: Flash02 },
      { slug: "3", title: l("Data parallelism"), summary: l("Split the batch, then stop storing copies."), Body: DataParallel03 },
      { slug: "4", title: l("Model parallelism"), summary: l("Split the computation across GPUs."), Body: ModelParallel04 },
      { slug: "5", title: l("Latency and the roofline"), summary: l("Prefill, decoding, and what limits speed."), Body: Latency05 },
      { slug: "6", title: l("KV cache"), summary: l("Reuse keys and values, without wasting memory."), Body: KvCache06 },
      { slug: "7", title: l("A smaller cache"), summary: l("Fewer and shorter vectors."), Body: SmallerCache07 },
      { slug: "8", title: l("Speculative decoding"), summary: l("Draft fast, verify in parallel."), Body: Speculative08 },
    ],
  },
  {
    id: "agents", num: 6, date: "Nov 6",
    title: l("AI Agents"),
    topics: l("RAG, tool calling, MCP, coding agents"),
    lessons: [
      { slug: "1", title: l("Why RAG"), summary: l("What a plain model misses, and fetching the right pieces."), Body: WhyRag01 },
      { slug: "2", title: l("Finding candidates"), summary: l("Meaning, keywords and ways to improve both."), Body: Search02 },
      { slug: "3", title: l("Ranking and measuring"), summary: l("Re-rank, then score the result."), Body: Ranking03 },
      { slug: "4", title: l("Tool calling"), summary: l("The model writes the call, your program runs it."), Body: Tools04 },
      { slug: "5", title: l("Many tools and MCP"), summary: l("Conflicts, routers and one shared protocol."), Body: Mcp05 },
      { slug: "6", title: l("Keeping the bill low"), summary: l("Order the prompt so the cache can be reused."), Body: Cost06 },
      { slug: "7", title: l("Agents and ReAct"), summary: l("Observe, plan, act, and agents that talk."), Body: Agent07 },
      { slug: "8", title: l("Context and coding agents"), summary: l("Compaction, memory, skills and subagents."), Body: Coding08 },
    ],
  },
  ...[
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
