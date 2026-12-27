import { lazy, type ComponentType } from "react";
import type { L } from "../i18n";
import { l } from "../components/ui";

// each lesson is its own file in the build, fetched when the lesson is opened
const load = <K extends string>(file: () => Promise<Record<K, ComponentType>>, name: K) =>
  lazy(() => file().then((m) => ({ default: m[name] })));

const Tokenization = load(() => import("./01-tokenization"), "Tokenization");
const Embeddings = load(() => import("./02-embeddings"), "Embeddings");
const Rnn = load(() => import("./03-rnn"), "Rnn");
const Attention = load(() => import("./04-attention"), "Attention");
const TransformerArch = load(() => import("./05-transformer"), "TransformerArch");
const EndToEnd = load(() => import("./06-end-to-end"), "EndToEnd");
const Families01 = load(() => import("./llms/01-families"), "Families01");
const Scaling02 = load(() => import("./llms/02-scaling"), "Scaling02");
const Moe03 = load(() => import("./llms/03-moe"), "Moe03");
const Positions04 = load(() => import("./llms/04-positions"), "Positions04");
const Efficiency05 = load(() => import("./llms/05-efficiency"), "Efficiency05");
const Decoding06 = load(() => import("./llms/06-decoding"), "Decoding06");
const Prompting07 = load(() => import("./llms/07-prompting"), "Prompting07");
const Pretraining01 = load(() => import("./training/01-pretraining"), "Pretraining01");
const Data02 = load(() => import("./training/02-data"), "Data02");
const Sft03 = load(() => import("./training/03-sft"), "Sft03");
const Lora04 = load(() => import("./training/04-lora"), "Lora04");
const Reward05 = load(() => import("./training/05-reward"), "Reward05");
const Alignment06 = load(() => import("./training/06-alignment"), "Alignment06");
const Reasoning07 = load(() => import("./training/07-reasoning"), "Reasoning07");
const Pipeline08 = load(() => import("./training/08-pipeline"), "Pipeline08");
const Loop01 = load(() => import("./rl/01-loop"), "Loop01");
const PolicyGradient02 = load(() => import("./rl/02-policy-gradient"), "PolicyGradient02");
const Problems03 = load(() => import("./rl/03-problems"), "Problems03");
const Advantages04 = load(() => import("./rl/04-advantages"), "Advantages04");
const Clipping05 = load(() => import("./rl/05-clipping"), "Clipping05");
const Grpo06 = load(() => import("./rl/06-grpo"), "Grpo06");
const BlindSpots07 = load(() => import("./rl/07-blind-spots"), "BlindSpots07");
const Distill08 = load(() => import("./rl/08-distillation"), "Distill08");
const Fit01 = load(() => import("./systems/01-fit"), "Fit01");
const Flash02 = load(() => import("./systems/02-flash-attention"), "Flash02");
const DataParallel03 = load(() => import("./systems/03-data-parallel"), "DataParallel03");
const ModelParallel04 = load(() => import("./systems/04-model-parallel"), "ModelParallel04");
const Latency05 = load(() => import("./systems/05-latency"), "Latency05");
const KvCache06 = load(() => import("./systems/06-kv-cache"), "KvCache06");
const SmallerCache07 = load(() => import("./systems/07-smaller-cache"), "SmallerCache07");
const Speculative08 = load(() => import("./systems/08-speculative"), "Speculative08");
const WhyRag01 = load(() => import("./agents/01-rag"), "WhyRag01");
const Search02 = load(() => import("./agents/02-search"), "Search02");
const Ranking03 = load(() => import("./agents/03-ranking"), "Ranking03");
const Tools04 = load(() => import("./agents/04-tools"), "Tools04");
const Mcp05 = load(() => import("./agents/05-mcp"), "Mcp05");
const Cost06 = load(() => import("./agents/06-cost"), "Cost06");
const Agent07 = load(() => import("./agents/07-agent"), "Agent07");
const Coding08 = load(() => import("./agents/08-coding"), "Coding08");
const Humans01 = load(() => import("./eval/01-humans"), "Humans01");
const Rules02 = load(() => import("./eval/02-rules"), "Rules02");
const Judge03 = load(() => import("./eval/03-judge"), "Judge03");
const Bias04 = load(() => import("./eval/04-bias"), "Bias04");
const AgentEval05 = load(() => import("./eval/05-agents"), "AgentEval05");
const Benchmarks06 = load(() => import("./eval/06-benchmarks"), "Benchmarks06");
const Trust07 = load(() => import("./eval/07-trust"), "Trust07");
const Practice08 = load(() => import("./eval/08-practice"), "Practice08");
const WhyDiffusion01 = load(() => import("./diffusion/01-why"), "WhyDiffusion01");
const Images02 = load(() => import("./diffusion/02-images"), "Images02");
const Continuous03 = load(() => import("./diffusion/03-embeddings"), "Continuous03");
const Masking04 = load(() => import("./diffusion/04-masking"), "Masking04");
const Training05 = load(() => import("./diffusion/05-training"), "Training05");
const Generate06 = load(() => import("./diffusion/06-generate"), "Generate06");
const Speed07 = load(() => import("./diffusion/07-speed"), "Speed07");
const Gap08 = load(() => import("./diffusion/08-gap"), "Gap08");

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
  {
    id: "eval", num: 7, date: "Nov 13",
    title: l("LLM Evaluation"),
    topics: l("pass@k, LLM-as-a-judge, benchmarks"),
    lessons: [
      { slug: "1", title: l("Judging by people"), summary: l("Why evaluation is hard, and how much raters agree."), Body: Humans01 },
      { slug: "2", title: l("Scoring by rule"), summary: l("Tests, pass@k and word overlap."), Body: Rules02 },
      { slug: "3", title: l("LLM-as-a-Judge"), summary: l("Let a model grade, then check the grader."), Body: Judge03 },
      { slug: "4", title: l("Judge biases"), summary: l("Position, length and self-preference."), Body: Bias04 },
      { slug: "5", title: l("Where agents fail"), summary: l("The call, the tool or the answer."), Body: AgentEval05 },
      { slug: "6", title: l("Benchmarks"), summary: l("What popular scores are made of."), Body: Benchmarks06 },
      { slug: "7", title: l("Can we trust the scores?"), summary: l("Benchmaxxing, cheating and cost."), Body: Trust07 },
      { slug: "8", title: l("Votes and best practices"), summary: l("Elo ratings and building your own evaluation."), Body: Practice08 },
    ],
  },
  {
    id: "diffusion", num: 8, date: "Nov 20",
    title: l("Diffusion LLMs"),
    topics: l("Continuous, discrete and masked diffusion"),
    lessons: [
      { slug: "1", title: l("Beyond one token at a time"), summary: l("What autoregression costs, and the draft-to-final idea."), Body: WhyDiffusion01 },
      { slug: "2", title: l("Diffusion for images"), summary: l("Add noise, then learn to remove it."), Body: Images02 },
      { slug: "3", title: l("Diffusion on embeddings"), summary: l("Noise the vectors, round back to words."), Body: Continuous03 },
      { slug: "4", title: l("Masking as noise"), summary: l("Discrete diffusion with [MASK]."), Body: Masking04 },
      { slug: "5", title: l("Training a diffusion LLM"), summary: l("Fill the blanks, and why that is the loss."), Body: Training05 },
      { slug: "6", title: l("Generating text"), summary: l("Coarse to fine, and fixing mistakes."), Body: Generate06 },
      { slug: "7", title: l("Making it fast"), summary: l("Caching, blocks and fewer steps."), Body: Speed07 },
      { slug: "8", title: l("Quality gap and outlook"), summary: l("Training signal, and pairing with AR models."), Body: Gap08 },
    ],
  },
  ...[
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
