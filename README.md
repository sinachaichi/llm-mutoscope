# LLM Mutoscope

[![Deploy](https://github.com/sinachaichi/llm-mutoscope/actions/workflows/deploy.yml/badge.svg)](https://github.com/sinachaichi/llm-mutoscope/actions/workflows/deploy.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Live site: https://sinachaichi.github.io/llm-mutoscope/**

![A tour of the interactive lessons: BPE merges, word2vec training in the browser, a mixture-of-experts router, a compute-budget slider, rotary positions and sampling temperature](docs/preview.gif)

Interactive, visual lessons on Transformers and large language models.

A mutoscope is the hand-cranked arcade machine you look into and turn a crank to watch a stack of pictures come alive. That is the idea here: look inside the model, turn the crank, and watch each step happen.

## Why this exists

I learn best when I can picture things: draw them, move them, watch them change. I watched Stanford's [CME 295 (Transformers & LLMs)](https://cme295.stanford.edu/) and liked it, and I wanted to see what more there was to understand beyond the lectures. So I decided to make my own learning process visual, one lesson at a time. Maybe it helps other people who learn the way I do.

I built this with the help of Claude Code.

Every concept is something you can look at and, where it makes sense, play with: sliders, text boxes, step-by-step walkthroughs. Numbers come from real code that is tested in this repository. Anything that is only there to show an idea (random weights, made-up ids) is labeled *illustrative*.

## What is in it

Built so far:

- **Session 1, Transformers:** tokenization, word representations, RNNs and the road to attention, self-attention, the Transformer architecture, and a full example from text to next-token distribution.
- **Session 2, Large Language Models:** model families, scaling laws, mixture of experts, rotary positions, cheaper attention, decoding, context and prompting.
- **Session 3, LLM Training:** pretraining, data and long context, supervised fine-tuning, LoRA, reward models, RLHF and DPO, reasoning, and a real training pipeline.
- **Session 4, Reinforcement Learning with LLMs:** the RL loop, policy gradients, baselines and credit, PPO (advantages and clipping), GRPO and its blind spots, on-policy distillation.
- **Session 5, LLM Systems:** GPU memory, FlashAttention, data and model parallelism, latency and the roofline, KV cache and PagedAttention, smaller caches, speculative decoding.
- **Session 6, AI Agents:** RAG, search and re-ranking with retrieval metrics, tool calling, MCP, prompt caching, the ReAct loop and A2A, context compaction, memory and coding agents.
- **Session 7, LLM Evaluation:** human ratings and agreement, pass@k, BLEU and ROUGE, LLM-as-a-judge and its biases, agent failures, benchmarks and their limits, Elo ratings.
- **Session 8, Diffusion LLMs:** noising and denoising, diffusion on embeddings, masked diffusion and its loss, generation and remasking, speed-ups, the gap to autoregressive models.

Later sessions are planned.

This is an unofficial study project. All explanations are written from scratch; the structure follows the public CME 295 syllabus.

## Contributing

Corrections and additions are welcome, especially:

- **Mistakes.** If an explanation, formula or number is wrong, open an issue or a pull request. Correctness matters more than anything else here.
- **Confusing parts.** If something is hard to follow, open an issue naming the lesson and the paragraph.
- **New visuals.** An interactive picture that makes a concept click is the best kind of contribution.

To contribute code, fork the repository, make your change on a branch and open a pull request against `main` (direct pushes to `main` are not accepted). Please keep to the existing style: every formula in LaTeX, no concept used before it is explained, more picture than text, and no quizzes. Run `npm test` and `npm run build` before you open the pull request.

## Contact

Found a mistake or want to talk about the project? Open an issue, or find me on [LinkedIn](https://www.linkedin.com/in/sinachaichi/).

## Run it

```bash
npm install
npm run dev      # development server
npm test         # unit tests for the math and the toy models
npm run build    # production build in dist/
```

Built with React, Vite, TypeScript and KaTeX. The site is static and works under any path, for example GitHub Pages.

## License

[MIT](LICENSE).
