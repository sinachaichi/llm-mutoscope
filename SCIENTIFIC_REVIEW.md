# LLM Mutoscope: scientific, educational and visual review (Phase A)

Reviewed on 2026-12-27, at commit `1341ebf`. No project files were changed during this phase.

## 1. Executive summary

The site is in good shape. It builds, type checks and passes its 87 tests. It has no console errors and no math rendering errors. Most explanations are correct, short and in a logical order, and most numbers are computed by code instead of typed by hand. All walkthroughs are stepped by the reader, so motion is never just decoration.

It is not yet ready to be trusted by an expert reader, for these reasons:

1. **One critical error.** The scaling lesson says a table lists training runs. It lists estimated values from the paper (S2-01).
2. **A few statements are wrong**: vocabulary size in the tokenizer demo, "the lookup keeps no trace of the order", the self-consistency rule, the reason BERT is pretrained, a note on the math checker, the GPU peak speed, and two different bandwidth numbers for the same kind of chip.
3. **Some figures can mislead**: the Transformer diagram has no residual connections, one button changes what it says it keeps fixed, and some heatmaps have no axes or legend.
4. **On a phone, large diagrams shrink until their labels cannot be read** (G-01).
5. **One important topic is missing**: prompt injection in the agents session.

Issue count: 1 critical, 12 high, 33 medium, 41 low.

## 2. What was reviewed

| Material | How |
|---|---|
| All 45 lessons in 6 sessions (6, 7, 8, 8, 8, 8) | Source read in full; every route opened in a browser at desktop and 375 px widths |
| Home, About, reviewer mode | Source read; Home and About opened in the browser |
| `src/components`, `src/lib`, `src/App.tsx`, `styles.css`, config, CI and deploy workflows, README | Source read |
| Tests | 87 of 87 pass. Test files were only partly read |
| Book: S. Pai, *Designing Large Language Model Applications*, O'Reilly, 2025 | Text of all 765 PDF pages read; a sample of figure pages viewed |
| Primary sources for doubtful claims | arXiv 2203.15556, 2404.10102, 2203.02155, 2205.14135, 2405.04434, 2402.03300, 2501.12948, 2602.15763; NVIDIA H200 page; Anthropic caching docs |
| Live site | Same asset file names as a local build of this commit |

Not reviewed: `docs/preview.gif`, sessions 7 to 9 (locked, no content), most book figures, and screenshots of every single walkthrough step (those were checked by script for label overlap and clipping, at desktop width only).

"Book p. N" below means PDF page N. Every book citation was later re-checked against that page. Entries marked *(corrected)* were wrong or claimed more than the book says; see section 7 of `SCIENTIFIC_REVIEW_FINAL.md`.

Where the book is wrong or too broad, it was not followed: p. 224 reverses where the original Transformer and modern models put layer normalization; p. 419 says the RLHF reference model is usually the one before supervised fine-tuning.

## 3. Scientific accuracy report

Classes: **I** incorrect, **O** oversimplified, **A** ambiguous or misleading, **M** missing information, **X** optional.
Change types: content, code, design, animation.

### Session 1: Transformers

| ID | Sev. | Class | Where | Problem and justification | Fix | Type |
|---|---|---|---|---|---|---|
| S1-01 | High | I | Tokenization, cost explorer (`visuals.tsx`) | "Vocabulary size V, rows in the embedding table" is computed as the number of distinct tokens that appear in the encoded sample text. A BPE vocabulary is the base characters plus one entry per merge, and it grows with every merge (book p. 191 *(corrected)*). The demo can show V going down | Compute V as base characters + merges | code |
| S1-02 | High | I | Embeddings, "one vector per word" demo | "Identical: the lookup keeps no trace of the order." The lookup returns the vectors in order. Only the average shown here loses it | Say that averaging loses the order | content |
| S1-03 | Medium | I | Tokenization, granularity | "BPE never fails" and "character level never fails" are true only if the base alphabet covers every input, for example bytes (book p. 194: unseen characters become unknown) | Add the condition and name byte-level BPE | content |
| S1-04 | Medium | A | Lessons 1-6 running example | "teddy bear" is used as one token, but the BPE shown in lesson 1 splits on spaces first, so it cannot produce it (book p. 190) | State once that the example treats "teddy bear" as one token to stay short | content |
| S1-05 | Low | O | Tokenization | The demo lowercases text without saying so (modern vocabularies keep case, book p. 171) | Say the demo lowercases | content |
| S1-06 | Low | A | Tokenization intro | "one word at a time" (it is one token); "a network can only add and multiply" (it also applies nonlinear functions) | Reword | content |
| S1-07 | Low | O | Tokenization, cost | "every token compared with every other": a causal model compares each token only with itself and earlier ones | Add "at most" | content |
| S1-08 | Low | X | Tokenization | "around 200,000 being common" is high; many open models use 128k to 256k (book p. 177) | "from about 100,000 to 250,000" | content |
| S1-09 | Low | A | Embeddings | "a few hundred dimensions" here, "hundreds to thousands" later | One phrase everywhere | content |
| S1-10 | Low | A | Embeddings, similar contexts | Caption says "mat" does not share contexts, but the pairs shown include shared "the" | Reword the caption | content |
| S1-11 | Low | O | Embeddings, negative sampling | The picture still shows a full softmax; negative sampling replaces it with a few yes/no classifiers | Say so in one line | content |
| S1-12 | Low | A | Embeddings | "That is the distributional hypothesis": the hypothesis is the starting assumption, not the result (book p. 209) | "This works because of..." | content |
| S1-13 | Low | I | RNN | "multi-classification" is used for tagging every token | "token tagging" | content |
| S1-14 | Low | A | Attention walkthrough | The text speaks of "teddy bear" and "cute" while the figure shows "the cat sat down" | Use the figure's words | content |
| S1-15 | Low | A | Attention | Text says β near 0 gives the plain average, the slider stops at 0.25; "order is invisible" holds only without a mask | Set slider minimum to 0; add "without a mask" | code, content |
| S1-16 | Medium | I | Transformer, parameters card | "most parameters sit in the feed-forward blocks". For the paper's base model: about 25M of 63M are in feed-forward layers, 19M in attention, 19M in embeddings. They are the largest part inside a layer, not most of the model | "the largest part of each layer" | content |
| S1-17 | Low | A | Transformer | "the dot product falls as tokens get further apart" (it falls overall, not at every step); "proved by a unit test for any weights" (a test checks cases, it does not prove); "we did not track down" reads unfinished | Reword | content |
| S1-18 | Medium | A | Transformer, label smoothing | Explained as "many next words are valid", but it spreads probability evenly over all tokens. Its purpose is to stop over-confidence (book p. 347) | Say that | content |
| S1-19 | Medium | A | End to end, step 5 | Text says the highest mass is on "Un" under a chart from random weights that shows otherwise | Say "a trained model would put..." | content |
| S1-20 | Low | A | End to end | "covered in session 5; not covered in this lecture" speaks about a course, not this site | Link the lesson | content |

### Session 2: Large Language Models

| ID | Sev. | Class | Where | Problem and justification | Fix | Type |
|---|---|---|---|---|---|---|
| S2-01 | Critical | I | Scaling laws, "the table behind the rule" | "Compute-optimal training runs reported by Hoffmann et al." and "the best runs use roughly twenty tokens per parameter". Table 3 of the paper is captioned "Estimated optimal training FLOPs and training tokens for various model sizes": they are projections. A 10T model was never trained. The models that were trained are in Table A9 | Call them estimates; say they come from fits to many smaller runs | content |
| S2-02 | High | I | Prompting, self-consistency | "If p < 0.5 more samples make things worse, the majority agrees on the wrong answer" and "upper estimate". True only if every wrong answer is the same one. With several different wrong answers, the right one can still win the vote: p = 0.4 against six wrong answers at 0.1 each | State the assumption (one wrong answer) and say that spread-out wrong answers help the vote | content, code (label) |
| S2-03 | High | I | Model families | "An encoder cannot be trained on translation pairs alone, so BERT is first trained on plain text." It could; the reason is that labelled data is scarce and plain text is plentiful | Give the real reason | content |
| S2-04 | High | I | Positions | "RoPE ... works for positions it has never seen". The formula is defined there, but models usually degrade beyond the trained length. Training lesson 2 says the opposite (and is right). ALiBi was designed for longer inputs (book p. 222, which covers ALiBi only; the RoPE limit comes from arXiv 2306.15595) *(corrected)* | "is defined for any position, but quality drops past the trained length unless the model is adapted" | content |
| S2-05 | Medium | I | Scaling laws | Kaplan exponents are shown without their condition (each holds when the other quantity is not the bottleneck) or that N counts non-embedding parameters | Add one line | content |
| S2-06 | Medium | M | Scaling laws, budget explorer | The curve uses Hoffmann's parametric fit. A 2024 replication (Besiroglu et al., arXiv 2404.10102) found this fit was wrong and disagrees with the paper's other two methods; the refit agrees with them | Add the caveat, or use the refitted constants and re-test | content or code |
| S2-07 | Low | A | Scaling laws, FLOPs vs FLOPS | "computer: 1e14 FLOPS" is a graphics card, not a typical computer | "gaming GPU" | content |
| S2-08 | Medium | A | Mixture of experts intro | "a bigger model is better" without "given enough data and compute" contradicts the Chinchilla lesson just before | Add the condition | content |
| S2-09 | Medium | O | Mixture of experts | The specialists analogy suggests experts learn topics. Published analyses (for example Mixtral) find no clear split by topic | Add one sentence | content |
| S2-10 | Medium | I | Positions, learned biases | "T5 learns one number per distance per head". It learns one per distance **bucket**, per head, shared by all layers | Fix wording | content |
| S2-11 | Low | A | Positions | "the FFN has no use for position" is too strong; RoPE "only down-weights" distant tokens (book p. 222 says it has a relative decay, but nothing forces it) | Soften both | content |
| S2-12 | Medium | O | Cheaper attention | A local sliding window "in many layers" and "in most models today". Only some model families use it | "in some models" | content |
| S2-13 | Medium | A | Cheaper attention | "window + global token" silently switches to a window that looks both ways | Say it is the two-way (encoder) pattern | content |
| S2-14 | Low | A | Cheaper attention | "queries need not be shared but keys and values can be" is garbled; "little quality lost" for MQA (arXiv 1911.02150 reports a minor loss, arXiv 2305.13245 warns it can lose quality; the book does not cover MQA) *(corrected)* | Reword | content |
| S2-15 | Low | O | Decoding | Generation "starts from [BOS]" (in use it starts from the prompt); guided decoding guarantees the format, not the content (book p. 320-322) | Reword | content |

### Session 3: LLM Training

| ID | Sev. | Class | Where | Problem and justification | Fix | Type |
|---|---|---|---|---|---|---|
| S3-01 | Medium | I | Reward model | "Real pipelines use on the order of 10,000 human comparisons". InstructGPT: 33k reward-model prompts, 4 to 9 ranked answers each, so ranked pairs were "an order of magnitude larger than the number of prompts" (arXiv 2203.02155, A.3) | "tens of thousands of prompts, hundreds of thousands of compared pairs" | content |
| S3-02 | Low | A | Alignment | "about 100,000 scored examples, far more than the reward model needed": not supported by the InstructGPT sizes (31k RL prompts) | Mark as a rough order, drop the comparison | content |
| S3-03 | Low | A | Pretraining data | "GLM-5 reports about 30 trillion". The report says 27T in the main corpus and 28.5T in total | "about 28 trillion" | content |
| S3-04 | Low | A | Reasoning | "DeepSeek-R1, the first open model to describe this recipe". Hard to verify; the group-based method itself came earlier (GRPO, arXiv 2402.03300, February 2024) | Drop "the first" | content |

### Session 4: Reinforcement Learning

| ID | Sev. | Class | Where | Problem and justification | Fix | Type |
|---|---|---|---|---|---|---|
| S4-01 | High | I | The RL loop, math checker note | "A real math checker also accepts equivalent forms, which is why the third math answer is scored 0 here". A checker that accepts equivalent forms would give such an answer 1, not 0 | Rewrite to match the three answers shown | content |
| S4-02 | Medium | A | Advantages | "The values are the lecture's example" speaks about a course the reader has not seen | "illustrative values" | content |
| S4-03 | Low | O | Advantages, PPO | "PPO changes ... maximises advantages": actor-critic already did; PPO's addition is limiting the step | Reword | content |
| S4-04 | Low | O | Clipping | Clipping removes the gain from moving further; it is not a hard limit on the ratio | Say so | content |
| S4-05 | Medium | M | On-policy distillation | The KL explorer shows two directions but the lesson never connects them to on-policy distillation. *(corrected: sampling from the student does not force the reverse KL)* | Add the sentence that connects them | content |
| S4-06 | Low | O | Policy gradient | An integral is written for a sum over token sequences | Use a sum, or say "sum or integral" | content |

### Session 5: LLM Systems

| ID | Sev. | Class | Where | Problem and justification | Fix | Type |
|---|---|---|---|---|---|---|
| S5-01 | High | I | Latency, roofline | Peak "1,979 TFLOPS (16-bit), from the H200 datasheet". The datasheet marks 1,979 "with sparsity". Dense peak is half, about 990 TFLOPS, so the ridge point is near 206 FLOPs/byte, not 412 | Use 990 and say "dense"; update the test | code, content |
| S5-02 | High | I | Does it fit, memory picture | HBM "about 1 TB/s", while the roofline uses 4.8 TB/s for the H200 | Use "a few TB/s" | content |
| S5-03 | Medium | M | FlashAttention, results table | 66.6/75.2 GFLOPs, 40.3/4.4 GB, 41.7/7.3 ms with no setup. They are for one setup: GPT-2 medium, length 1024, head dimension 64, 16 heads, batch 64, A100, forward and backward (arXiv 2205.14135, Figure 2) | Add the setup and source | content |
| S5-04 | Low | O | FlashAttention | S = QKᵀ is written without the 1/√d scale used earlier | Add "(scaling left out)" | content |
| S5-05 | Medium | O | Latency | "Decoding is limited by memory" holds for small batches; large batches move toward compute | Add "for one request at a time" | content |
| S5-06 | Medium | A | KV cache vs agents cost | "about a tenth" here, "10 to 40 times less" in the agents session | One phrase: "often a tenth of the price or less" | content |
| S5-07 | Medium | I | Smaller cache, MLA | "short latent vector: the only thing stored". DeepSeek-V2 also stores a small separate key for RoPE (arXiv 2405.04434, section 2.1.3) | "almost the only thing stored", with one line about it | content |
| S5-08 | Low | O | Does it fit | HBM is described as off the chip; it is in the same package, beside the compute die | Reword | content |

### Session 6: AI Agents

| ID | Sev. | Class | Where | Problem and justification | Fix | Type |
|---|---|---|---|---|---|---|
| S6-01 | High | M | Whole session | Agents read web pages, files and tool results, and nothing warns that such text can carry instructions (prompt injection) or that generated code must run isolated (book p. 513 covers running model-written code and p. 535 injection by users; text from web pages and files, and sandboxing, come from OWASP LLM01 and the Claude docs) *(corrected)* | A short card in the agent lesson | content |
| S6-02 | Medium | O | Better search | Bi-encoder shown as two separate encoders; many models use one shared encoder (book p. 563, 578 only say that some use two) *(corrected)* | "the same encoder, run separately on each" | content |
| S6-03 | Medium | A | Tool calling | The model writes GPS coordinates it has no way to know | Show where they come from (user context) | content |
| S6-04 | Medium | M | Cost | No word on cache lifetime or on writing to the cache costing extra (book p. 466; Anthropic docs: entries expire after 5 minutes or 1 hour, writes cost 1.25x or 2x) | One sentence | content |
| S6-05 | Low | A | Agent loop | "AgentExecutor" is a class in one library, listed beside protocols | Label it "a library class" | content |
| S6-06 | Low | A | RAG | How chunk embeddings are made is not said; "the third setting" is left unexplained | Add one line each | content |

## 4. Content and language review

The writing is plain, short and consistent. Every lesson opens with a short story. Terms are almost always introduced before use. The issues below are the exceptions.

| ID | Sev. | Where | Problem | Fix |
|---|---|---|---|---|
| C-01 | Medium | Model families | "Decoder only: no fine-tuning needed". A base model needs instruction tuning to follow requests (book p. 270-271) | "no new output head needed; a prompt is enough for many tasks" |
| C-02 | Medium | Model families | "decoder-only is the one that stayed". Encoder models are still used for search, ranking and classification (book p. 231-232, 556; and this site's own agents session) | "became the main choice for generating text" |
| C-03 | Medium | Better search (agents 2) | "prompt caching" is used before lesson 6 explains it | Add a short gloss or remove it |
| C-04 | Low | Agent loop (agents 7) | "compaction" and "guardrails" are used before they are explained | Add a short gloss |
| C-05 | Low | Context and coding agents | "almost full" for a window at exactly 16,400 of 16,400 | "full" |
| C-06 | Low | On-policy distillation, last table | "step size: bounded by teacher" mixes two kinds of thing | Reword the row |

## 5. Visual and animation review

### How motion works on this site

Only the About page plays by itself (with a pause button and a slider, and it stays still when the reader asks for reduced motion). Everything else is a **walkthrough**: the reader presses Next, and the figure changes state. So timing and speed are under the reader's control, and the questions are whether each step shows a real stage of a process and whether the order is right.

### Every animation

"Motion" is what changes between steps. "OK" in the last column means accurate, useful and well ordered.

| Lesson | Animation | Concept | What the change stands for | Verdict |
|---|---|---|---|---|
| About | Crank, 60 frames | Next-token prediction | Tokens appear, the last one looks back, a distribution forms, one word is picked | OK. Labelled illustrative |
| 1.1 | BPE training | Merging frequent pairs | Each step is one merge in the real algorithm | OK |
| 1.2 | Embedding lookup | Id to row of E | Row is selected | OK |
| 1.2 | Skip-gram network | Training the proxy task | Highlight moves input, hidden, output, gradient | Right order. Unreadable on a phone (G-01) |
| 1.3 | Unrolled RNN | Sequential computation | One hidden state per step | OK |
| 1.3 | Seq2seq to attention | Bottleneck, then attention | Links appear | Step 1 has no arrows at all, so the flow is not shown (V-02) |
| 1.4 | Attention math | Q, K, V to output | One matrix per step | OK |
| 1.5 | Transformer diagram | Data flow | Active block is highlighted | No residual connections drawn (V-01) |
| 1.6 | End to end run | Full forward pass | Real matrices from a tiny random model | OK, except the step 5 text (S1-19) |
| 3.1 | Training paradigms | Pretrain then tune | Stages appear | OK |
| 3.6 | RLHF pipeline | Reward model, then RL | Data moves stage to stage | OK |
| 3.8 | GLM-5 training line | Stages of a real recipe | Stage highlighted in order | OK |
| 4.1 | RL loop | State, action, reward | Loop is traced | OK |
| 4.2 | Gradient derivation | Log-derivative trick | One line of algebra per step | OK |
| 4.2 | Cost of sampling | Sequential generation, parallel scoring | Tokens one by one, then all at once | OK. Five steps share almost the same text (V-07) |
| 4.3 | Credit | All tokens get the same reward | Colour spreads over all steps | OK |
| 4.4 | Value function | Value after each token | Bars grow | OK |
| 4.5 | Three policies | ref, old, current | Policies advance per batch | OK |
| 4.6 | GRPO group | Group, reward, advantage | Matches the algorithm order | OK |
| 4.7 | Credit grid | Noisy credit | True vs assigned signal | OK |
| 4.8 | Teacher check | Per-token penalty | Penalised tokens marked | "out." is also marked, against the text's logic (V-06) |
| 5.1 | GPU memory | HBM and SRAM | Parts light up, data trip | OK apart from S5-02 |
| 5.2 | Standard attention | Trips to HBM | Matrices written and read | OK |
| 5.2 | FlashAttention tiles | Tiling, online softmax | Tile advances block by block | OK. The best animation on the site |
| 5.3 | Data parallel | Split batch, combine gradients | Order is correct | OK |
| 5.4 | Model parallel | TP, PP, CP, EP | What is split changes | OK |
| 5.5 | Prefill and decode | Two phases | Highlight moves | OK apart from S5-05 |
| 5.6 | KV cache | Cache grows per token | New entry appended | OK |
| 5.7 | MLA | Compress and expand | Expansion appears | S5-07 |
| 5.8 | Speculative decoding | Draft, verify, reject | Matches the algorithm | OK |
| 6.1 | RAG | Retrieve, augment, generate | Stages in order | OK |
| 6.2 | HyDE | Search with an imagined answer | Correct order | OK |
| 6.3 | Re-ranking | Score each pair, sort | Chunks move up | OK |
| 6.4 | Tool call | Model writes, program runs | Correct order | OK apart from S6-03 |
| 6.5 | Tool router | Select tools first | Set shrinks | OK |
| 6.6 | Prefix cache | Only the unchanged start is reused | Cached part highlighted | OK |
| 6.7 | Agent trace | Observe, plan, act | Lines appear in order | OK |

### Figures and interactive parts

| ID | Sev. | Where | Problem | Fix | Type |
|---|---|---|---|---|---|
| V-01 | High | Transformer diagram | Every sub-layer says "Add & Norm" but no arrow goes around the sub-layer. The residual path, the most important thing "Add" means, is invisible | Draw a skip arrow from the input of each sub-layer to its Add & Norm | design |
| V-02 | Medium | RNN, seq2seq step 1 | Words, the vector c and the decoder outputs are not connected | Arrows: words into c, c into the decoder | design |
| V-03 | High | Positions, "move both 5 positions" | The button limits m to 25 and n to 30 separately, so it can change n − m and the score, under a line saying the score does not change | Move both only while both fit | code |
| V-04 | Medium | Positions, frequencies | Only the first 16 rotation blocks are drawn, so for larger d the slow ones are never seen | Sample blocks across the whole range and say so | code |
| V-05 | Medium | Positions, bias heatmap | No axis labels or legend; blocked future cells look like "bias 0" | Label rows and columns, hatch blocked cells, add a small scale | design |
| V-06 | Low | Distillation, teacher check | The final "out." is highlighted as penalised | Highlight only the token the text names | code |
| V-07 | Low | Policy gradient, cost | Five identical step texts | Merge steps or vary the text | content |
| V-08 | Medium | Colour meaning | Orange means good or positive across the site, but in the prompting demo right is blue and wrong is orange. The causality table colours changed cells red although change is expected | Orange or green for right, red for wrong; neutral colour for "changed" | code |
| V-09 | Medium | RNN, vanishing gradient chart | Log scale with no y axis values | Add ticks | code |
| V-10 | Low | Transformer, position heatmap | Caption says "first 64 dimensions" of a 64-dimensional encoding; no axis labels | Fix caption, label axes | design |
| V-11 | Low | Speculative decoding chart | The exact demo does not mark the target distribution it should match | Add target marks | code |
| V-12 | Low | End to end, inference | Top-5 lists do not add to 1 and do not say "top 5" | Label them | content |
| V-13 | Low | Attention, scaling experiment | Label reads ∂softmax/∂S, but S means QKᵀ elsewhere and the value is taken with respect to the softmax input | Rename | content |

## 6. Structure and learning flow

The order of sessions and lessons is sound: tokens, vectors, sequence models, attention, the Transformer, then families, scaling, variants, training, RL, systems and agents. Each session builds on the earlier ones, and the running "teddy bear" example ties them together.

Problems:

- Forward references: C-03, C-04.
- Two lessons disagree about RoPE and long inputs: S2-04.
- Two sessions give different cache discounts: S5-06.
- The distillation lesson stops one step before its own conclusion: S4-05.
- Agents has no safety step between "the agent can act" and "coding agents": S6-01.
- Repetition is low. The cost of attention appears in several sessions, each time for a new purpose.

## 7. Technical implementation review

| ID | Sev. | Area | Problem | Fix |
|---|---|---|---|---|
| G-01 | High | Mobile | SVG figures scale down as one picture. At 375 px some labels render at 3.5 to 6 px (worst: Tokenization, Word representations, RNN, Attention) | Give large figures a minimum width inside a horizontal scroll box, or draw a stacked layout |
| G-02 | Medium | Navigation | Choosing a lesson in the sidebar keeps the old scroll position (the previous/next buttons do scroll to the top) | Scroll to top on every route change |
| G-03 | Medium | Accessibility | Home session cards and the brand are clickable `div`s, not reachable by keyboard | Use links |
| G-04 | Medium | Accessibility | Several sliders, selects and text inputs have no accessible name (7 on Tokenization, 5 on Word representations, 3 on Attention) | Wrap in `label` or add `aria-label` |
| G-05 | Low | Page title, favicon | Title never changes between lessons; no favicon | Set `document.title`; add an icon |
| G-06 | Low | Storage | One `localStorage` read happens during render without `try` | Guard it |
| G-07 | Low | Performance | One 850 kB script (261 kB gzipped); no code splitting | Load sessions lazily |
| G-08 | Low | Math | Notation differs between lessons (W^Q and W_q) | One form |
| G-09 | Low | Repository | The book PDF is untracked in a public repository; one `git add .` would publish it | Ignore it |

Also checked, no problem found: build, type check, tests, console errors, KaTeX errors, label overlap and clipping on desktop in every walkthrough step, page-level horizontal scroll on mobile (2 px on Tokenization only), reduced motion, dark mode switch in code.

## 8. Prioritized issue list

1. **Critical:** S2-01
2. **High:** S1-01, S1-02, S2-02, S2-03, S2-04, S4-01, S5-01, S5-02, S6-01, V-01, V-03, G-01
3. **Medium:** S1-03, S1-04, S1-16, S1-18, S1-19, S2-05, S2-06, S2-08, S2-09, S2-10, S2-12, S2-13, S3-01, S4-02, S4-05, S5-03, S5-05, S5-06, S5-07, S6-02, S6-03, S6-04, C-01, C-02, C-03, V-02, V-04, V-05, V-08, V-09, G-02, G-03, G-04
4. **Low:** the rest

## 9. Recommended improvements

Beyond the fixes above, in order of value:

1. Add automated tests for facts the figures depend on: vocabulary size grows with merges; "move both" keeps the score.
2. Show a source line under every number taken from a paper or datasheet, with its setup.
3. Give each diagram a narrow-screen layout.
4. Optional, supported by the book: note that embedding similarity handles negation poorly (book p. 564-566), in the search lesson.

No new topics are needed beyond the prompt injection card. The book covers data cleaning, quantization, adapters, chunking methods and other subjects the site leaves out; adding them is not required.
