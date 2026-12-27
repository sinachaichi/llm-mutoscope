# Editorial review: final report

This report closes `EDITORIAL_REVIEW.md` and `EDITORIAL_ACTION_PLAN.md`.

## 1. Summary

The text was in good shape after the two earlier scientific reviews. The main
problems were in how ideas were shown: two broken formulas, many controls that
added clicks but no understanding, and figures that did not fit a phone.

All findings are fixed, except ANI-03, which was kept on purpose. Nothing has
been committed or deployed.

## 2. Issues identified

| Group | Findings | Worst severity |
|---|---|---|
| Scientific accuracy | SCI-01 to SCI-08 | Critical |
| Content and writing | TXT-01 to TXT-05 | Medium |
| Visual integrity | VIS-01 to VIS-07 | Medium |
| Unnecessary visualizations | UNN-01 to UNN-05 | High |
| Consistency and animation | CON-01, CON-02, ANI-01 to ANI-04 | Medium |
| Mobile and accessibility | MOB-01 to MOB-04, A11Y-01, A11Y-02 | High |
| Technical | TEC-01 to TEC-03 | High |

Four more problems appeared while checking the rendered pages: MOB-05 to
MOB-07 and A11Y-03. They are listed in section 13 of the review.

## 3. Scientific improvements

- **SCI-01:** the square root in the scaled softmax was invisible, so the
  formula read as `softmax(S / d_k)`. A page style was changing the SVG that
  KaTeX uses to draw the root.
- **SCI-02:** a doubled backslash printed `sqrtd_k`.
- **SCI-03:** a sentence written as an equation in the PPO lesson is now a
  sentence.
- **SCI-04:** long context: only the slowly turning pairs of dimensions meet
  new angles.
- **SCI-05:** the sparse mixture-of-experts formula uses the renormalised
  weights, as the code does.
- **SCI-06:** guided decoding guarantees the format only with a correct grammar
  and an output that is not cut off.
- **SCI-07:** the hybrid search note now says that each score list is divided
  by its maximum first.
- **SCI-08:** math that was plain text is typeset.
- Figures no longer draw random, untrained weights as if they were results
  (VIS-01, VIS-02).

The book citation for SCI-01 in the review was wrong (p. 112 is about
datasets). It is now chapter 4, PDF p. 219.

## 4. Visualizations removed or simplified

The rule was: keep a control when the reader sees a mechanism change. Replace
it when it only reveals fixed content or does one multiplication.

| In the source code | Before | After |
|---|---|---|
| Step-by-step walkthroughs | 36 | 17 |
| Sliders | 65 | 45 |
| Choice pills | 67 | 14 |
| Inputs | 21 | 9 |
| Buttons | 33 | 23 |

These count places in the source, not controls on screen.

- **Replaced by text, a list or a table:** the MCP connector sliders (now
  "N × M without a shared protocol, N + M with one"), the GPU memory
  multiplication, the multi-head heatmaps, the three-searches widget, the
  FLOPs time slider and several rows of chips that were only lists.
- **Replaced by one static figure:** walkthroughs for the RL loop, the policy
  gradient steps, data parallelism, prefill and decoding, latent attention, the
  tool router, prompt caching and the agent task trace, among others.
- **Shown side by side instead of behind a toggle:** model families, position
  methods, pre-norm and post-norm, and other comparisons.
- **Removed:** the third tokenizer widget.

The full list, item by item, is in section 12 of the review.

## 5. Visualizations kept or improved

- Kept because the reader sees a mechanism: BPE merging, training word2vec,
  gradient reach, the attention computation, removing the softmax scaling,
  RoPE rotation, sampling settings, guided decoding, routing and collapse,
  policy-gradient updates, clipping, forward and reverse KL, streaming softmax,
  the KV cache, speculative decoding and context compaction.
- Improved: the word2vec, attention and RNN figures have layouts for narrow
  screens; the Transformer walkthrough shows one half at a time on a phone; an
  overlapping RNN label and the growing arrowheads in the architecture figure
  are fixed.
- ANI-03 (the "Finish the layer" step) is kept: it is the only step that
  highlights the feed-forward block of the decoder.

## 6. Content improvements

- A long tokenizer paragraph is split.
- An unclear chart axis and an unexplained shading now have labels.
- Repeated tables and examples are kept once.
- Text that said "click" or "slide" next to a removed control is rewritten.

## 7. Mobile and accessibility improvements

- Long formulas shrink a little to fit, or are split into lines.
- Charts, tables and diagrams have narrow layouts.
- The padding example stays a true rectangle on a phone.
- Step dots have 24 px touch targets and sit on their own row on a phone.
- All 24 kinds of lesson figure now have a name for screen readers.
- Clickable chips that the keyboard could not reach are gone.

## 8. Technical improvements

- Each lesson is loaded when it is opened. The main script went from about
  858 kB (264 kB gzip) to 527 kB (162 kB gzip).
- If a lesson file fails to download, the page says so and offers a reload.
- Figure styles no longer reach into KaTeX output.
- Code that became unused is removed, with its one test.
- No new dependency.

## 9. Files modified

- App and shared parts: `src/App.tsx`, `src/components/ui.tsx`,
  `src/styles.css`
- Lessons: files in `src/lessons/` for all six sessions, including
  `index.ts`, `visuals.tsx`, `llms/kit.tsx` and `rl/parts.tsx`
- Library: `src/lib/math.ts`, `src/lib/agents.ts`, `src/lib/agents.test.ts`
- Documents: `EDITORIAL_REVIEW.md`, `EDITORIAL_ACTION_PLAN.md`, this file

`git status` also shows changes from the two earlier reviews, which are not
committed either.

## 10. Tests and validation results

| Check | Result |
|---|---|
| Type check | passes |
| Unit tests | 87 of 87 pass (one test left with the code it tested) |
| Production build | passes; still warns that the main script is over 500 kB |
| Every formula found in the source, rendered with KaTeX | 560, no errors |
| Built site: home, About and 45 lessons at 1280 px and 375 px | no console errors, no missing files, no broken internal links |
| Using sliders, buttons, text fields, menus and checkboxes on those pages | 652 actions, no odd values or formula errors |
| Screenshots of every card and walkthrough step | 314 at each width |
| Blocking one lesson file | message shown, rest of the site works |
| Dark mode | three pages looked at on a phone width |
| Figure names | 50 figures on screen at first load, all named |

**What was looked at by eye.** The screenshot sheets for both widths were
reviewed during the work, and the cards changed by the last fixes were
captured and checked again. The About page, unchanged in this round, was
looked at on a phone width only. Dark mode was only sampled.

**What the automatic checks missed.** Several phone faults were found only by
looking: hidden table columns, a broken padding rectangle and clipped chart
labels. Looking is still needed after future changes.

## 11. Remaining concerns

- The main script is still large. Splitting out KaTeX would be the next step.
- A figure name says what a figure is. It does not replace the data in it. The
  step texts and captions carry that.
- Some phone layouts are long, for example the two-meanings word vectors.
- On the About page the word reel is wider than its card on a narrow phone and
  scrolls sideways.
- External links were not checked.

## 12. Items that need human verification

1. **Real devices:** only headless Chrome on Linux was used. Please try iOS
   Safari, Android Chrome and Firefox.
2. **Screen reader:** no screen reader was run.
3. **Keyboard:** controls are normal buttons and inputs, but a full
   keyboard-only pass was not done. The points in the cosine similarity figure
   can only be clicked with a mouse; the menus below them do the same job.
4. **Teaching choices:** removing controls is a judgement. Please skim the
   changed lessons and restore any interaction you miss. The earlier version of
   every file is in git.
5. **Science:** the claims checked in the two earlier reviews were not checked
   again in this round.
