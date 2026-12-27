# Editorial review: science, teaching and visuals

This is the audit (Phase A). It was written before any change of this round.
Implementation status is added at the end of each table row or in section 12.

## 0. Scope and method

- Read the source of all 45 lessons, the shared components, the styles, the About page and the app shell.
- Rendered every card and every walkthrough step in headless Chrome at 1280 px and at 375 px (380 screenshots per width) and looked at all of them.
- Built on the two earlier reviews (`SCIENTIFIC_REVIEW_FINAL.md`), including the book check there. Book pages below are PDF pages of Pai, *Designing Large Language Model Applications*, O'Reilly, 2025.
- Not covered: Firefox, Safari, a real phone, a screen reader, dark mode.

Severity: **Critical** shows wrong science. **High** breaks understanding. **Medium** slows or may mislead. **Low** is polish.
Type: content, code, design, animation.

## 1. Executive summary

The science of the text is in good shape after the two earlier reviews. The problems now are in how things are shown.

1. Two formulas render wrongly. The square root of the scaled dot-product softmax is invisible (SCI-01), and a LaTeX escape prints `sqrtd_k` (SCI-02).
2. Many widgets add clicks but no understanding: walkthroughs that reveal a static list, toggles that hide one half of a comparison, sliders that change one multiplication.
3. On phones several diagrams show only their left part. In some walkthroughs the step text talks about something that is off screen.
4. A few figures draw random numbers as if they were results.

Plan: fix the two formulas, make diagrams fit phones, replace low-value widgets with text, tables or static diagrams, and keep the interactions where a learner sees a mechanism change.

## 2. Scientific accuracy findings

| ID | Where | What the project shows | What is correct, and why it matters | Sev. | Fix (type) |
|---|---|---|---|---|---|
| SCI-01 | Self-attention walkthrough, steps 5 and 6 (`styles.css` `.walk-viz svg`) | `S/ 3` and `softmax(S/ d_k)`: the radical sign is invisible | `S/√3` and `softmax(S/√d_k)` (Vaswani et al., 2017, eq. 1; book chapter 4, PDF p. 219). The reader learns a wrong formula. A page style also resizes the SVG that KaTeX uses to draw the radical. | Critical | Exclude KaTeX from the figure style (code) |
| SCI-02 | FlashAttention, "The expensive part of attention" (`systems/02`) | `1/sqrtd_k` in italics | `1/√d_k`. A doubled backslash in a JSX attribute. | High | One backslash (code) |
| SCI-03 | PPO advantages, opening formula (`rl/04`) | `J(θ) = advantages + stay close` set as an equation | This is not an equation. The real objective is a clipped ratio times the advantage, minus a KL penalty (Schulman et al., 2017). | Medium | Say it in a sentence (content) |
| SCI-04 | LLM Training, long inputs (`training/02`) | At 128K the model meets "angles it never saw" | True for the slowly turning pairs of dimensions. Fast pairs wrap around the circle and already saw every angle (Su et al., 2021). | Low | Name the slow pairs (content) |
| SCI-05 | MoE router formula (`llms/03`) | `ŷ = Σ g_i E_i(x)` next to "gate 0.46 → weight 0.61" | In sparse mode the code renormalises, so the sum uses the weights `w_i`, not the gates. | Low | Use `w_i` and define it (content) |
| SCI-06 | Guided decoding (`llms/06`) | Guiding "makes it certain" | It guarantees the format only if the grammar is right and the output is not cut off by a length limit. | Low | Add the condition (content) |
| SCI-07 | Hybrid search note (`agents/02`) | "a weighted sum of the two scores" | The code first divides each score list by its own maximum, which changes the ranking. | Low | Say so (content) |
| SCI-08 | Clipping walkthrough (`rl/05`); cost table (`attention`) | `π_ref`, `π_old`, `π_θ`, `O(n² · d)` as plain text | All math should be typeset the same way as everywhere else. | Low | LaTeX (code) |

The other claims checked in the two earlier reviews were not re-derived here.

## 3. Content and writing findings

| ID | Where | Problem | Sev. | Fix |
|---|---|---|---|---|
| TXT-01 | Tokenization, "What real LLMs do" | One paragraph carries five ideas | Medium | Split into short paragraphs |
| TXT-02 | Self-consistency chart (`llms/07`) | Axis "samples (every second step)" is unclear | Low | "number of samples k (odd)" |
| TXT-03 | On-policy distillation shading (`training/07`) | Darker tokens have no legend | Low | Add a legend |
| TXT-04 | Group advantages appear three times (training 7, RL 6 twice); parallel cuts appear as a walkthrough and a table; FLOPs/FLOPS appear twice | Repetition | Medium | Keep one of each where possible |
| TXT-05 | Text that says "click", "slide" or "drag" near widgets that will be removed | Would point at nothing | Medium | Rewrite with each change |

## 4. Scientific integrity of visualizations

| ID | Where | Problem | Sev. | Fix |
|---|---|---|---|---|
| VIS-01 | End-to-end walkthrough, steps 3 to 6 | Heatmaps and bars of random, untrained weights. They look like attention patterns and results. | Medium | Show the shapes only, with empty grids |
| VIS-02 | Multi-head attention card | Heatmaps of random weights presented as "what heads do" | Medium | Replace with a table of shapes and parameters |
| VIS-03 | Letter-blind demo (tokenization) | The end-of-word piece shows as an empty box next to an id | Medium | Show it as a space mark |
| VIS-04 | RNN walkthrough | `h0=0` overlaps the first box | Medium | Move the label |
| VIS-05 | Self-attention walkthrough, last step | `A × V = AV` wraps, leaving `=` alone on a row | Low | Keep the equation in one layout |
| VIS-06 | Transformer architecture, highlighted skip arrows | Arrowheads grow three times with the highlight | Low | Fixed arrowhead size |
| VIS-07 | Word2vec training card at 0 epochs | An empty loss chart | Low | Show it after the first epochs |

## 5. Unnecessary visualizations and interactions

| ID | Pattern | Examples | Sev. | Fix |
|---|---|---|---|---|
| UNN-01 | Sliders for one multiplication or addition | MCP N×M against N+M, FLOPs time, weights memory, tokenizer bits per byte, LoRA size, attention cost grid | High | Text or a small table |
| UNN-02 | Toggles that hide one half of a comparison | Model families, position entry, pre and post norm, reasoning chain, SFT before and after | Medium | Show both |
| UNN-03 | Walkthroughs that only reveal a fixed list or diagram | Training pipeline (7 steps), ReAct trace (9 steps), sampling cost (7 steps) | High | One static figure and a short list |
| UNN-04 | Chips or boxes that are only a list | Era timeline, training memory, agent harness, A2A names | Low | Plain list |
| UNN-05 | A third tokenizer widget | "Train your own BPE" | Low | Remove |

## 6. Visual consistency

| ID | Problem | Sev. | Fix |
|---|---|---|---|
| CON-01 | Some comparisons are side by side, others behind toggles | Medium | One rule: compare side by side |
| CON-02 | Plain-text math in a few places | Low | SCI-08 |

The colour roles (orange good or current, blue second, green third, grey fixed), cards and chips are consistent and are kept.

## 7. Animation and step quality

Only the About reel plays by itself; it can be paused and it respects reduced motion. All other movement is stepped by the reader.

| ID | Problem | Sev. | Fix |
|---|---|---|---|
| ANI-01 | RNN walkthrough repeats "read the next word" four times | Low | Fewer steps |
| ANI-02 | Seq2seq step 4 repeats the heatmap of step 3 | Low | Move its text below the figure |
| ANI-03 | Architecture step "finish the layer" adds nothing | Low | Merge into the previous step |
| ANI-04 | FlashAttention tiles has a step that only says "and so on" | Low | Remove it |

## 8. Educational structure

The order of sessions and lessons is sound, each lesson opens with its problem, and there are no forward references that block understanding. The same teddy-bear examples run through the sessions. No new topic is proposed. The main structural gain is removing interaction that competes with the key idea.

## 9. Mobile and accessibility

| ID | Problem | Sev. | Fix |
|---|---|---|---|
| MOB-01 | Walkthrough figures scroll sideways and hide what the step describes: architecture decoder, unrolled RNN, word2vec output layer, attention chain, RLHF score, training pipeline | High | Narrow layouts, or show the part the step talks about |
| MOB-02 | Data-parallel boxes break words: "mode / l", "gradi / ent" | High | No mid-word breaks |
| MOB-03 | Static diagrams and charts are cut at the right edge (tokenization roadmap, LoRA, packing) | Medium | Wrapping layouts |
| MOB-04 | Wide display formulas scroll | Low | Smaller display math on phones |
| A11Y-01 | Step dots are 10 px targets | Medium | Larger hit area |
| A11Y-02 | Clickable `span` chips cannot be reached by keyboard (two-meanings card) | Medium | Removed with that interaction, or use buttons |

## 10. Technical implementation

| ID | Problem | Sev. | Fix |
|---|---|---|---|
| TEC-01 | One script of about 858 kB (264 kB gzip) holds every lesson | Medium | Load each lesson when it is opened |
| TEC-02 | Figure CSS reaches into KaTeX output (cause of SCI-01) | High | Scope the rule |
| TEC-03 | Widgets to be removed leave code and one library function unused | Low | Delete them |

Tests (88), type check and build passed at the start of this round. No console error appeared on any screenshot.

## 11. Prioritized recommendations

1. SCI-01, SCI-02.
2. SCI-03 to SCI-08, VIS-01 to VIS-03.
3. UNN-01 to UNN-05 with TXT-05.
4. MOB-01, MOB-02, then MOB-03, MOB-04, A11Y.
5. The remaining VIS, ANI, TXT items.
6. TEC-01.

## 12. Visualization inventory

Every figure and widget, lesson by lesson. Plain prose cards are not listed.

Classes: **KEEP**, **SIMPLIFY** (same idea, less machinery), **TEXT** (replace with text or a table), **REDESIGN** (new layout).

### Session 1, Transformers

| # | Lesson and item | Concept, purpose | Class | Why |
|---|---|---|---|---|
| 1 | 1 · Era timeline | History, orientation | TEXT | A list of four lines |
| 2 | 1 · Pipeline roadmap | Text to vectors, road map | REDESIGN | Useful; cut off on phones |
| 3 | 1 · What is worth numbering (pills, bars) | Why tokens | TEXT | Three rows of counts; the bar view of sentences is 8 equal bars |
| 4 | 1 · Three choices table | Trade-off | KEEP | Right form |
| 5 | 1 · Three ways to cut (text input) | Word, character, subword | KEEP | Own text shows unknown words |
| 6 | 1 · BPE walkthrough, 8 steps | Merge algorithm | KEEP | Sequential algorithm |
| 7 | 1 · Every text is bytes (input) | Byte level | KEEP | Own text shows multi-byte characters |
| 8 | 1 · What a cut costs (slider, table, grid, plot) | Vocabulary against length | SIMPLIFY | Keep slider and plot; the solid grid adds nothing |
| 9 | 1 · What the model receives (input) | Letters are invisible | SIMPLIFY | One fixed example says it |
| 10 | 1 · Train your own BPE | BPE again | TEXT | Third BPE widget |
| 11 | 1 · Batch padding (checkbox) | Padding | SIMPLIFY | Padding always shown |
| 12 | 2 · One-hot dot products (identity table) | No similarity | TEXT | The sentence above already says it |
| 13 | 2 · Lookup walkthrough, 4 steps | Embedding table | KEEP | Shows indexing against multiplication |
| 14 | 2 · word2vec walkthrough, 6 steps | Proxy task, gradient | REDESIGN | Keep; fit phones |
| 15 | 2 · Two proxy tasks (chips, window, toggle) | Skip-gram, CBOW | SIMPLIFY | Show both tasks at once |
| 16 | 2 · Train word2vec (live) | Geometry emerges | KEEP | Real change over time |
| 17 | 2 · Cosine and analogy playground | Cosine similarity | KEEP | Direction is geometric |
| 18 | 2 · What a fixed table cannot see (toggle) | Static vectors | SIMPLIFY | Show both examples |
| 19 | 3 · Unrolled RNN, 6 steps | Recurrence | SIMPLIFY | Fewer steps |
| 20 | 3 · Gradient reach (slider, log bars) | Vanishing gradient | KEEP | Exponential effect of `s` |
| 21 | 3 · LSTM forget gate (slider, bars) | Cell path | TEXT | It is `f^k` |
| 22 | 3 · Summary table | Comparison | KEEP | Right form |
| 23 | 3 · Sequence to sequence, 4 steps | Attention idea | SIMPLIFY | Last step repeats |
| 24 | 4 · Attention walkthrough, 7 steps | Q, K, V, softmax, AV | KEEP | Central mechanism |
| 25 | 4 · Shapes table | Bookkeeping | KEEP | Right form |
| 26 | 4 · Soft dictionary (β slider) | Sharpness of softmax | KEEP | Non-obvious effect |
| 27 | 4 · Who looks at whom (query pills, bars, matrix, mask) | Weights, causal mask | SIMPLIFY | Matrix and mask are enough |
| 28 | 4 · Remove the scaling (slider) | Why √d_k | KEEP | Experiment |
| 29 | 4 · Ignoring padding (sequences, mask) | Padding mask | SIMPLIFY | One sequence, one toggle |
| 30 | 4 · Cost grid (slider) | n² | TEXT | Repeats the table below |
| 31 | 4 · Cost table | Attention against recurrence | KEEP | Right form |
| 32 | 5 · Architecture walkthrough, 12 steps | Data flow | REDESIGN | Keep on desktop; show one half on phones; merge one step |
| 33 | 5 · Positional encoding (heatmap, plot, checkbox) | Position | KEEP | Pattern and proof |
| 34 | 5 · Multi-head (h pills, heatmaps) | Head shapes | TEXT | Random weights mean nothing |
| 35 | 5 · Three attention layers table | Q, K, V sources | KEEP | Right form |
| 36 | 5 · Residual and norm (slider, table) | LayerNorm | SIMPLIFY | One fixed table |
| 37 | 5 · Parameter table | Where weights are | KEEP | Right form |
| 38 | 5 · Dropout and label smoothing (2 sliders, chips, 2 charts) | Regularisation | SIMPLIFY | Fixed example and one curve |
| 39 | 6 · End-to-end walkthrough, 7 steps | Whole forward pass | SIMPLIFY | Shapes, not random values |
| 40 | 6 · Teacher forcing (buttons) | Causal mask | KEEP | A real test of the mask |
| 41 | 6 · Next token loop | Inference | KEEP | Sequential process |

### Session 2, Large language models

| # | Lesson and item | Concept, purpose | Class | Why |
|---|---|---|---|---|
| 42 | 1 · Three ways to use the Transformer (toggle) | Masks by family | SIMPLIFY | Three masks side by side |
| 43 | 1 · What each model can use (click a word) | Bidirectional or causal | SIMPLIFY | One fixed word |
| 44 | 1 · Two training games (pair toggle) | BERT tasks | SIMPLIFY | Show both pairs |
| 45 | 1 · Same model, three jobs (pills, table) | Adapting | SIMPLIFY | Show the three together |
| 46 | 2 · Sentence probability (slider) | Chain rule | SIMPLIFY | Full table is enough |
| 47 | 2 · Decoder to LLM block (toggle) | Removing cross-attention | SIMPLIFY | Before and after together |
| 48 | 2 · More is better (toggle, plot) | Power law | SIMPLIFY | Both plots visible |
| 49 | 2 · FLOPs and FLOPS (slider, table) | Compute time | TEXT | Division |
| 50 | 2 · Fixed budget explorer | Compute-optimal size | KEEP | Curve with a minimum |
| 51 | 2 · Compute-optimal table | 20 tokens per parameter | KEEP | Right form |
| 52 | 3 · Router (tokens, dense or sparse, k) | Routing | KEEP | Mechanism |
| 53 | 3 · Balance (slider) | Balancing loss | KEEP | Non-obvious measure |
| 54 | 3 · Routing collapse (simulation) | Collapse | KEEP | Change over time |
| 55 | 3 · Recent designs (presets) | Expert counts | TEXT | Small table |
| 56 | 4 · Where position enters (toggle) | Input or attention | SIMPLIFY | Side by side |
| 57 | 4 · Distance penalty (ALiBi) | Bias on scores | SIMPLIFY | The on/off button repeats the grey bars |
| 58 | 4 · Rotation (RoPE) | Relative angle | KEEP | Geometry |
| 59 | 4 · Many rotations (slider, 16 bars, curve) | Speeds and decay | SIMPLIFY | Keep the curve |
| 60 | 5 · Who reads whom (masks) | Attention patterns | KEEP | Pattern comparison |
| 61 | 5 · Long reach (sliders) | Receptive field | KEEP | Grows with layers |
| 62 | 5 · Kept while generating (slider) | Key and value cache | SIMPLIFY | One fixed picture; session 5 animates it |
| 63 | 5 · Share keys and values (pills, context slider) | MHA, GQA, MQA | SIMPLIFY | Three side by side; ratios do not depend on length |
| 64 | 5 · Where normalisation sits (toggle) | Pre or post norm | SIMPLIFY | Side by side |
| 65 | 5 · LayerNorm and RMSNorm (4 sliders) | Difference | SIMPLIFY | Two fixed inputs |
| 66 | 5 · Then and now table | Summary | KEEP | Right form |
| 67 | 6 · Greedy and beam | Search | KEEP | Comparison that depends on k |
| 68 | 6 · Sampling (T, k, p) | Sampling | KEEP | Distribution changes shape |
| 69 | 6 · Temperature 0 | Rounding | KEEP | Computed proof |
| 70 | 6 · Guided JSON (step slider) | Masking | KEEP | Step-wise process |
| 71 | 7 · Context window (slider) | Window | SIMPLIFY | One fixed picture |
| 72 | 7 · Teach by showing (toggle) | Zero, one, few-shot | SIMPLIFY | Show them together |
| 73 | 7 · Reasoning (toggle) | Chain of thought | SIMPLIFY | Side by side |
| 74 | 7 · Majority vote (slider, curve) | Self-consistency | KEEP | Non-obvious curve |

### Session 3, LLM training

| # | Lesson and item | Concept, purpose | Class | Why |
|---|---|---|---|---|
| 75 | 1 · Transfer learning walkthrough | Pretrain then tune | SIMPLIFY | Static figure |
| 76 | 1 · Six training examples (slider, table) | Shifted targets | KEEP | Shows what each position sees |
| 77 | 1 · Bits per byte (slider, bars) | Tokenizer-free loss | TEXT | One formula with a worked example |
| 78 | 2 · Corpus mixture (pills) | Data kinds | TEXT | A list |
| 79 | 2 · Model collapse (resampling) | Collapse | KEEP | Change over time |
| 80 | 2 · Long inputs (slider, toggle) | Frequency interpolation | SIMPLIFY | Before and after together |
| 81 | 2 · Packing (toggle) | Chunk or pack | SIMPLIFY | Side by side |
| 82 | 2 · Pretrained output | Only continues text | KEEP | Plain example |
| 83 | 3 · Graded tokens (toggle) | Loss mask | SIMPLIFY | Two rows |
| 84 | 3 · Training pairs (pills) | Examples | TEXT | A table |
| 85 | 3 · Before and after SFT (toggle) | Effect | SIMPLIFY | Both answers |
| 86 | 4 · LoRA size (pills, slider, boxes) | Low rank | SIMPLIFY | Fixed figure and table |
| 87 | 4 · Low-rank approximation (heatmaps) | Rank | KEEP | Visual quality against rank |
| 88 | 4 · Adapters (pills) | Swapping | SIMPLIFY | Fixed figure |
| 89 | 5 · Three kinds of preference (toggle) | Data forms | TEXT | A table |
| 90 | 5 · Scores to probability (2 sliders, sigmoid) | Bradley-Terry | SIMPLIFY | Only the difference matters: one slider |
| 91 | 5 · Train a reward model | Learning | KEEP | Change over time |
| 92 | 6 · RLHF walkthrough | Two stages | REDESIGN | Keep; fit phones |
| 93 | 6 · How far to move (β slider) | Reward hacking | KEEP | Trade-off |
| 94 | 6 · DPO (2 sliders) | DPO loss | TEXT | Worked table |
| 95 | 6 · RLHF or DPO table | Comparison | KEEP | Right form |
| 96 | 7 · Reasoning chain (toggle) | Chain output | SIMPLIFY | Both |
| 97 | 7 · Graded against its group (click) | Group advantage | KEEP | First meeting with the idea |
| 98 | 7 · Watch the right answer win | Learning | KEEP | Change over time |
| 99 | 7 · Where the signal comes from (pills) | SFT, RL, distillation | SIMPLIFY | Three rows with a legend |
| 100 | 8 · Recipe walkthrough, 7 steps | Stages of one report | SIMPLIFY | A list in order |

### Session 4, Reinforcement learning

| # | Lesson and item | Concept, purpose | Class | Why |
|---|---|---|---|---|
| 101 | 1 · RL loop walkthrough | Agent, action, reward | SIMPLIFY | One static figure |
| 102 | 1 · Checker (pills) | Verifiable reward | TEXT | Right is 1, wrong is 0 |
| 103 | 1 · Two tables | Sources, symbols | KEEP | Right form |
| 104 | 2 · Derivation walkthrough | Log-derivative trick | SIMPLIFY | Four equations in a column |
| 105 | 2 · REINFORCE bandit | Updates | KEEP | Change over time |
| 106 | 2 · Sampling cost walkthrough, 7 steps | Writing is sequential | SIMPLIFY | One figure |
| 107 | 3 · Baseline (slider) | Variance | KEEP | Non-obvious |
| 108 | 3 · Credit walkthrough | Token credit | SIMPLIFY | Static |
| 109 | 3 · Huge update chips | Step size | TEXT | The table says it |
| 110 | 3 · Summary formula of words | Summary | TEXT | Words are not math |
| 111 | 4 · Opening pseudo-equation | Roadmap | TEXT | SCI-03 |
| 112 | 4 · Value walkthrough | Value over tokens | KEEP | Change over time |
| 113 | 4 · Advantage (token pills) | Differences | SIMPLIFY | Show all four |
| 114 | 4 · Value head figure | Architecture | KEEP | Small static figure |
| 115 | 5 · Clipping plot | Clip | KEEP | Shape of the function |
| 116 | 5 · Many updates (update slider) | Drift | SIMPLIFY | The slider only cuts the line |
| 117 | 5 · Three policies walkthrough | ref, old, current | SIMPLIFY | Static |
| 118 | 5 · Four models chips | PPO cost | TEXT | A sentence |
| 119 | 6 · Group walkthrough | GRPO | KEEP | Ordered process |
| 120 | 6 · Group baseline (click) | Same as item 97 | TEXT | Repeats |
| 121 | 6 · PPO and GRPO table | Comparison | KEEP | Right form |
| 122 | 7 · Length bias (slider) | 1/length | KEEP | Effect of length |
| 123 | 7 · Credit grid walkthrough | Credit noise | SIMPLIFY | Two static grids |
| 124 | 7 · Label every step chips | Cost | TEXT | A sentence |
| 125 | 8 · Forward and reverse KL | Mode seeking | KEEP | Non-obvious |
| 126 | 8 · Teacher walkthrough | Dense signal | SIMPLIFY | Static |
| 127 | 8 · Self-distillation figure and tables | Summary | KEEP | Right form |

### Session 5, LLM systems

| # | Lesson and item | Concept, purpose | Class | Why |
|---|---|---|---|---|
| 128 | 1 · GPU memory walkthrough | HBM, SRAM | SIMPLIFY | One static figure |
| 129 | 1 · Do the weights fit (pills, slider) | Memory | TEXT | Multiplication |
| 130 | 1 · FLOPs table; training memory chips | Words | KEEP table, TEXT chips | A list |
| 131 | 2 · Standard attention walkthrough | Memory traffic | KEEP | Sequence of reads and writes |
| 132 | 2 · Streaming softmax | Running sums | KEEP | Algorithm |
| 133 | 2 · Tiles walkthrough | FlashAttention | SIMPLIFY | Drop the empty step |
| 134 | 2 · Measured table | Evidence | KEEP | Right form |
| 135 | 3 · Data parallel walkthrough | Gradients | SIMPLIFY | Static figure |
| 136 | 3 · ZeRO (pills, GPU slider) | Sharding | KEEP | Shares change |
| 137 | 3 · "Is this model parallelism" chips | Contrast | TEXT | A sentence |
| 138 | 4 · Four cuts walkthrough | Kinds of split | TEXT | Merge into the table |
| 139 | 4 · Pipeline bubble | Idle time | KEEP | Process over time |
| 140 | 5 · TTFT chips | Terms | TEXT | A list |
| 141 | 5 · Latency (sliders) | What dominates | KEEP | Two terms compete |
| 142 | 5 · Roofline | Memory or compute bound | KEEP | Graph with a ridge |
| 143 | 5 · Prefill and decoding walkthrough | Two phases | SIMPLIFY | Side by side |
| 144 | 6 · KV cache walkthrough | Cache grows | KEEP | Growth |
| 145 | 6 · Paged blocks | Fragmentation | KEEP | Layout changes |
| 146 | 7 · Cache size (pills, slider) | GQA, MLA | SIMPLIFY | Fixed bars |
| 147 | 7 · Latent attention walkthrough | Compression | SIMPLIFY | Static |
| 148 | 7 · "So far" chips | Summary | TEXT | A list |
| 149 | 8 · Draft and verify walkthrough | Speculative decoding | KEEP | Order matters |
| 150 | 8 · Exactness (slider) | Accept rule | KEEP | Invariance is visible |
| 151 | 8 · Proof and tables | Summary | KEEP | Right form |

### Session 6, AI agents

| # | Lesson and item | Concept, purpose | Class | Why |
|---|---|---|---|---|
| 152 | 1 · Limits table; knowledge base flow | Motivation, indexing | KEEP | Small and clear |
| 153 | 1 · RAG walkthrough | Retrieve, augment, generate | KEEP | Central flow |
| 154 | 1 · Chunking (sliders) | Size and overlap | KEEP | Cuts move |
| 155 | 2 · Bi-encoder and contextual flows | Encoding | KEEP | Structure |
| 156 | 2 · Three searches (pills, weight) | Ranking difference | SIMPLIFY | One table with three scores |
| 157 | 2 · HyDE walkthrough | Guess then search | SIMPLIFY | Static |
| 158 | 3 · Re-rank walkthrough | New order | SIMPLIFY | Before and after |
| 159 | 3 · Metrics (click) | NDCG and others | KEEP | Position matters |
| 160 | 3 · grep chip | Code search | TEXT | Inline code |
| 161 | 4 · Tool call walkthrough | Who runs what | KEEP | Order matters |
| 162 | 4 · Tables and code | Setup | KEEP | Right form |
| 163 | 5 · Router walkthrough | Tool selection | SIMPLIFY | Static |
| 164 | 5 · Connector count (2 sliders, bars) | N×M, N+M | TEXT | Obvious arithmetic |
| 165 | 5 · Clash table, who is who | MCP | KEEP | Right form |
| 166 | 6 · Cached prefix walkthrough | Shared start | SIMPLIFY | Static |
| 167 | 6 · Order of prompt parts (pills, slider) | Cache reuse | SIMPLIFY | Drop the discount slider |
| 168 | 7 · Harness chips | Parts of an agent | TEXT | A list |
| 169 | 7 · ReAct loop figure | Loop | KEEP | Small static figure |
| 170 | 7 · Thermostat trace, 9 steps | Trace | SIMPLIFY | Show the whole trace |
| 171 | 7 · Protections table | Safety | KEEP | Right form |
| 172 | 7 · Agent-to-agent chips | Names | TEXT | A sentence |
| 173 | 8 · Compaction (pills) | Three methods | KEEP | Compare what survives |
| 174 | 8 · Tables, coding flow, subagent flows | Structure | KEEP | Small static figures |

### Other pages

| # | Item | Class | Why |
|---|---|---|---|
| 175 | About: mutoscope reel | KEEP | The identity of the site |
| 176 | About: four principle tiles | KEEP | Playful, outside the lessons |
| 177 | Home: session cards | KEEP | Navigation |

## 13. Implementation status

Implemented. Details and test results are in `EDITORIAL_REVIEW_FINAL.md`.

| Findings | Status |
|---|---|
| SCI-01 to SCI-08 | Fixed |
| TXT-01 to TXT-05 | Fixed |
| VIS-01 to VIS-07 | Fixed (VIS-03 by showing and explaining the `_` mark) |
| UNN-01 to UNN-05, CON-01, CON-02 | Done, following the inventory in section 12 |
| ANI-01, ANI-02, ANI-04 | Done |
| ANI-03 | Kept: it is the only step that highlights the decoder's feed-forward block |
| MOB-01 to MOB-04 | Fixed |
| A11Y-01, A11Y-02 | Fixed |
| TEC-01 to TEC-03 | Done |

Found during the work and fixed:

| ID | Problem | Status |
|---|---|---|
| MOB-05 | Larger step dots wrapped into two or three rows on phones | Fixed |
| MOB-06 | Long display formulas, several charts and a few tables were cut off on phones | Fixed |
| MOB-07 | The padding "rectangle" wrapped into uneven rows on phones | Fixed |
| A11Y-03 | Lesson figures had no name for screen readers | Fixed |
