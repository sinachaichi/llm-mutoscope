# LLM Mutoscope: final review report

Date: 2026-12-27. Base commit: `1341ebf`. The changes are in the working tree; nothing is committed or published.

The first audit is in `SCIENTIFIC_REVIEW.md` and describes the site **before** these changes. The checklist is in `REVIEW_ACTION_PLAN.md`.

## 1. Result

| Severity | Found | Fixed |
|---|---|---|
| Critical | 1 | 1 |
| High | 12 | 12 |
| Medium | 33 | 33 |
| Low | 41 | 40 |

The one open item is G-07 (code splitting).

## 2. Issues found and fixed

Each ID is described in `SCIENTIFIC_REVIEW.md`. The main ones are below with the reason for the change.

### Scientific improvements

| ID | Change | Why |
|---|---|---|
| S2-01 | The scaling table is now called estimates, not training runs | Table 3 of Hoffmann et al. holds projections |
| S1-01 | The cost explorer shows the real vocabulary size (base symbols plus merges). New function `vocabSize` with a test | The old number could go down when merges were added |
| S1-02 | Word order is lost by averaging, not by the lookup | The lookup returns vectors in order |
| S2-02 | Self-consistency states that all wrong samples give one answer | The rule fails when wrong answers differ |
| S2-03 | BERT is pretrained because labelled data is scarce | The old reason was false |
| S2-04 | RoPE is defined at any position but quality drops past the trained length | Two lessons disagreed |
| S4-01 | Rewrote the math checker note | It said the opposite of what it meant |
| S5-01 | H200 peak is now 990 TFLOPS (dense), not 1,979 | The datasheet number is "with sparsity" |
| S5-02 | Memory bandwidth is "a few TB/s" | It disagreed with the roofline lesson |
| S6-01 | New card on prompt injection with three protections | Agents read untrusted text |
| S4-05 | Connected the two KL directions to on-policy distillation, without saying it always uses the reverse one | See section 7 |
| S1-16, S1-18, S1-19 | Corrected where the parameters are, why label smoothing is used, and what step 5 of the full run shows | Each did not match the numbers or the method |
| S2-05, S2-06 | Added the conditions of the Kaplan fits and the replication caveat on the Hoffmann fit | Missing context |
| S3-01, S3-03 | Corrected the InstructGPT data size and the GLM-5 token count | Checked against the papers |
| S5-03, S5-07 | Added the FlashAttention measurement setup and the extra key that MLA stores | Checked against the papers |

Added after the book pass, one or two sentences each: similarity does not capture negation, what a hallucination is, what quantization is, and that an agent needs a step limit. The "384 experts" preset now has one shared expert.

Smaller wording and precision fixes cover the other S and C items.

### Visual and animation improvements

| ID | Change |
|---|---|
| V-01 | The Transformer diagram now draws the residual arrow around every sub-layer |
| V-02 | The sequence-to-sequence figure has arrows for the whole flow |
| V-03 | "Move both" can no longer change the distance between the two tokens |
| V-04 | The rotation speeds shown are spread over all blocks |
| V-05 | The bias heatmap has row and column numbers, a legend and grey blocked cells |
| V-06, V-07 | Only the named token is marked; the five cost steps have different texts |
| V-08 | One colour meaning for right, wrong and changed |
| V-09 | The log chart has axis values |
| V-10, V-12, V-13 | Clearer captions and labels |
| V-11 | The speculative decoding chart marks the target |

Two label overlaps found during the final check were also fixed ("cat" and "dog" in the training figure, and two column labels in the attention heads).

### Technical improvements

| ID | Change |
|---|---|
| G-01 | On phones, wide figures stop shrinking and scroll sideways |
| G-02 | Every page opens at the top |
| G-03 | The home cards and the brand are links, so the keyboard reaches them |
| G-04 | Every slider, select and text field has a name |
| G-05, G-06 | Page titles, a favicon, and a guarded storage read |
| G-08, G-09 | One notation for the weight matrices; PDF files are ignored by git |

## 3. Files modified

- App: `index.html`, `.gitignore`, `src/App.tsx`, `src/styles.css`, `src/components/ui.tsx`
- Library and tests: `src/lib/bpe.ts`, `src/lib/lib.test.ts`
- Lessons: `src/lessons/01` to `06`, `visuals.tsx`, and files in `agents/`, `llms/`, `rl/`, `systems/`, `training/`

`git diff --stat` lists all 42 files.

## 4. Checks

| Check | Result |
|---|---|
| Tests | 88 of 88 pass (87 before, 1 new) |
| Type check | Clean |
| Production build | Works. One warning about script size (G-07) |
| All 47 routes and 169 walkthrough steps, at 1280 px and 375 px (script) | No console errors, math errors, page-wide horizontal scroll, label overlaps, clipped labels or unnamed fields |
| Changed figures | A sample was viewed by eye; the rest were checked by the script |

## 5. Remaining concerns

- **G-07.** The script is 858 kB (264 kB gzipped). Loading each session on demand would help slow connections.
- **Phones.** Scrolling sideways keeps labels larger, but the reader cannot see a wide figure at once. The smallest label is 7.6 px. A stacked layout per figure would be better.
- **Scaling explorer.** It still draws Hoffmann's original fit, with a caveat. Using the refitted constants is the alternative.
- **Tests.** No automated test yet for the "move both" button.
- **README preview.** `docs/preview.gif` was not reviewed or re-recorded, so it may show old figures.

## 6. Needs research or a human check

| Item | What to check |
|---|---|
| S2-12 (sliding windows are used only in some models) | The change only narrows the old claim; no survey of current models was done |
| Prompt caching prices and lifetimes, GPU datasheet numbers, open-model sizes | These change over time |
| Book figures | Only a sample of figure pages was viewed |
| Browsers and devices | Only the built-in Chromium browser was used. No Firefox, Safari, real phone, screen reader or full keyboard pass |
| Dark mode | Not viewed after the changes |
| Sessions 7 to 9 | Locked, so there is nothing to review yet |

## 7. Source traceability

Book: S. Pai, *Designing Large Language Model Applications*, O'Reilly, first edition, 2025. "p." is the PDF page. "Not covered" means a search of the book text found no support either way. The book was treated as one source, not as the authority.

### 7.1 Corrections and new explanations

| ID | Claim reviewed | Book (chapter, page) | Primary source | Decision and reason |
|---|---|---|---|---|
| S1-01 | BPE vocabulary grows with each merge | Ch. 3, p. 191 | Sennrich et al., arXiv 1508.07909 | Accepted. Both give size = first symbols + merges |
| S1-03 | BPE "never fails" | Ch. 3, p. 194 | None needed | Accepted. Unseen characters fail without byte-level BPE |
| S1-04 | "teddy bear" as one token | Ch. 3, p. 188-190 | arXiv 1508.07909 (no pairs across word boundaries) | Note added |
| S1-02 | The lookup loses word order | Not covered | Follows from the code | Corrected: only the average loses order |
| S1-16 | Most parameters are in feed-forward layers | Not covered | Vaswani et al., arXiv 1706.03762 (sizes); count computed here | Rejected the old claim |
| S1-18 | Purpose of label smoothing | Ch. 6, p. 346-347 | Müller et al., arXiv 1906.02629 | Accepted: it limits over-confidence |
| S1-19 | Step 5 of the full run | Not covered | The demo's own output | Text now speaks of a trained model |
| V-01 | Residual path around each sub-layer | Not covered in the text | arXiv 1706.03762, section 3.1 | Arrows drawn |
| S2-01 | The scaling table lists training runs | Ch. 1, p. 35-36 (the idea only) | Hoffmann et al., arXiv 2203.15556, Table 3 | Corrected: they are estimates |
| S2-02 | Majority voting always hurts when p < 0.5 | Ch. 5, p. 320 (the method only) | Follows from probability | Assumption now stated |
| S2-03 | An encoder cannot learn from translation pairs | Ch. 4, p. 231 (gives other difficulties) | Own reasoning | Old claim removed |
| S2-04 | RoPE works at unseen positions | Ch. 4, p. 222 (ALiBi only) | Chen et al., arXiv 2306.15595 | Wording: quality "can drop" unless adapted |
| S2-05 | Kaplan power laws | Ch. 1, p. 35 | Kaplan et al., arXiv 2001.08361 | Added: other factors not limiting, embeddings not counted |
| S2-06 | The Hoffmann parametric fit | Not covered | Besiroglu et al., arXiv 2404.10102 | Caveat added |
| S2-08 | "A bigger model is better" | Ch. 1, p. 35-36 | arXiv 2203.15556 | Condition added |
| S2-09 | Experts specialise by topic | Ch. 4, p. 236-237 (no such claim) | Mixtral, arXiv 2401.04088 (no clear topic pattern) | Caveat added |
| S2-10 | T5 learns one number per distance | Not covered | T5, arXiv 1910.10683, section 2.1 | Corrected: per range, per head, shared by layers |
| S2-13 | Window with global tokens looks both ways | Not covered | Longformer, arXiv 2004.05150 | Said to be the encoder pattern |
| S2-14 | Sharing keys and values costs little | Not covered | arXiv 1911.02150 and 2305.13245 | "Usually a small loss" |
| C-01 | Decoder-only models need no fine-tuning | Ch. 5, p. 270-271 | None needed | Rejected the old claim |
| C-02 | Only decoder-only models "stayed" | Ch. 4, p. 231-232; Ch. 11, p. 556 | None needed | Narrowed to text generation |
| S3-01 | Size of the reward model data | Not used | InstructGPT, arXiv 2203.02155, A.3 | Corrected |
| S4-01 | What a math checker accepts | Not covered | The demo's own checker | Sentence rewritten |
| S4-05 | On-policy distillation uses reverse KL | Not covered | MiniLLM, arXiv 2306.08543 (reverse); GKD, arXiv 2306.13649 (forward on most tasks) | **Rejected as a general rule.** "Often paired", not always |
| S5-01, S5-02 | H200 peak speed and bandwidth | Not covered | NVIDIA H200 page | Corrected |
| S5-03 | FlashAttention measurements | Not covered | arXiv 2205.14135, Figure 2 | Setup added |
| S5-05 | Decoding is limited by memory | Ch. 9 (not stated this way) | Roofline computed here | "For one request at a time" added |
| S5-06, S6-04 | Price and lifetime of cached input | Ch. 9, p. 464-466 | Anthropic prompt caching docs | Accepted; current docs also list a one hour option |
| S5-07 | MLA stores only the latent vector | Not covered | DeepSeek-V2, arXiv 2405.04434, 2.1.3 | "Almost all" |
| S6-01 | Outside text can steer an agent; least access, sandbox, human approval | Ch. 10, p. 513 (generated code), p. 534-535 (guardrails, injection by users) | OWASP LLM01:2025; Greshake et al., arXiv 2302.12173; Claude docs, "Mitigate jailbreaks and prompt injections" | Card accepted. The indirect attack and the protections rest on these sources, not the book |
| S6-02 | Query and chunk use one shared encoder | Ch. 11, p. 563, 578 (some use two) | Sentence-BERT, arXiv 1908.10084 (shared); DPR, arXiv 2004.04906 (two) | "Often", not "usually" |
| New | Similarity does not capture negation | Ch. 11, p. 565-566 | Related: Kassner and Schütze, arXiv 1911.03343 (masked word tests) | Added as "can", since the direct evidence is the book's one model |
| New | Hallucination | Ch. 1, p. 73 | Kalai et al., arXiv 2509.04664 | Added: the site never named it, and it motivates RAG |
| New | Quantization | Ch. 9, p. 487 | Dettmers et al., arXiv 2208.07339 | Added: the memory slider already offered 1 byte without saying what it is |
| New | Agents can loop; limit the steps | Ch. 10, p. 504 (loops) | Common practice for the limit | Added |
| New | 384-expert preset | Not covered | Kimi K2, arXiv 2507.20534, Table 2 | One shared expert added |

### 7.2 Proposals from the book that were rejected or left out

| Book | Proposal | Reason |
|---|---|---|
| Ch. 4, p. 224 | The original Transformer normalised at the start of the block | Rejected: it is the reverse (arXiv 1706.03762; Xiong et al., arXiv 2002.04745) |
| Ch. 8, p. 419 | The RLHF reference model is usually the one before supervised fine-tuning | Rejected: InstructGPT measures KL from the fine-tuned model (arXiv 2203.02155) |
| Ch. 1, p. 37-38 | Emergent abilities | Left out: debated, and no lesson needs it |
| Ch. 3 | WordPiece and Unigram tokenizers | Left out: BPE already carries the idea |
| Ch. 4, p. 223 | Models with no position encoding | Left out: a side branch |
| Ch. 6-7 | Adapters, prefix tuning, model merging | Left out: LoRA already covers the idea |
| Ch. 9 | Early exit, more quantization methods | Left out: one sentence on quantization is enough here |
| Ch. 10, p. 532 | Reflection prompts | Left out: adds a technique, not an idea |
| Ch. 12, p. 592 and around | Chunking methods | Left out: the lesson shows the main trade-off |

### 7.3 Errors in the first audit found by this pass

1. MQA was cited to book p. 222. The book does not cover MQA.
2. Prompt injection was cited to book p. 513 and 534-536. The book does not cover text hidden in web pages or files, or sandboxing.
3. The RoPE limit was cited to book p. 222, which is about ALiBi.
4. The audit said sampling from the student means using the reverse KL. It does not, and the sentence added to the lesson was fixed.
5. "Most models use one shared encoder" was not shown by the book.

### 7.4 Coverage by topic

| Topic | Result of the book check |
|---|---|
| Tokenization, embeddings, positions | Claims hold after S1 and S2 fixes |
| Transformers, attention, architectures | No new gap; book p. 224 not followed |
| Scaling laws | The book is brief (Ch. 1); details rest on the papers |
| Pretraining, fine-tuning, reinforcement learning, alignment | One error of ours fixed (S4-05); book p. 419 not followed |
| Inference optimization | Quantization named. FlashAttention, MLA and roofline are not in the book |
| RAG and retrieval | Negation and hallucination added |
| Agents and tool use | Step limit added |
| Prompt injection and security | Sources go beyond the book |
