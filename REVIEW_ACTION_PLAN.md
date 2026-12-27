# Review action plan

Details for each ID are in `SCIENTIFIC_REVIEW.md`. Work from top to bottom.

## 1. Critical and high

- [x] S2-01 Scaling table: estimates, not training runs
- [x] S1-01 Cost explorer: real vocabulary size
- [x] S1-02 Order is lost by averaging, not by lookup
- [x] S2-02 Self-consistency: state the assumption
- [x] S2-03 Reason for pretraining BERT
- [x] S2-04 RoPE beyond the trained length
- [x] S4-01 Math checker note
- [x] S5-01 H200 dense peak speed
- [x] S5-02 HBM bandwidth
- [x] S6-01 Prompt injection and sandbox card
- [x] V-01 Residual arrows in the Transformer diagram
- [x] V-03 "Move both" button
- [x] G-01 Readable diagrams on phones (wide figures now scroll sideways; the smallest label is 7.6 px)

## 2. Medium

- [x] Session 1: S1-03, S1-04, S1-16, S1-18, S1-19
- [x] Session 2: S2-05, S2-06, S2-08, S2-09, S2-10, S2-12, S2-13
- [x] Sessions 3 and 4: S3-01, S4-02, S4-05
- [x] Sessions 5 and 6: S5-03, S5-05, S5-06, S5-07, S6-02, S6-03, S6-04
- [x] Content: C-01, C-02, C-03
- [x] Visual: V-02, V-04, V-05, V-08, V-09
- [x] Technical: G-02, G-03, G-04

## 3. Low

- [x] Session 1: S1-05 to S1-15, S1-17, S1-20
- [x] Session 2: S2-07, S2-11, S2-14, S2-15
- [x] Sessions 3 to 6: S3-02, S3-03, S3-04, S4-03, S4-04, S4-06, S5-04, S5-08, S6-05, S6-06
- [x] Content: C-04, C-05, C-06
- [x] Visual: V-06, V-07, V-10, V-11, V-12, V-13
- [x] Technical: G-05, G-06, G-08, G-09
- [ ] Technical: G-07 (code splitting). Left open: it needs a change in how lessons load and gives no gain in content or clarity

## 4. Checks after the changes

- [x] Tests, type check and build pass
- [x] Every route has no console or math errors
- [x] Changed figures checked at desktop and phone widths
- [x] `SCIENTIFIC_REVIEW_FINAL.md` written

## 5. Book pass

- [x] Re-check every book citation on its page
- [x] Verify disputed claims in primary sources
- [x] Correct the on-policy distillation sentence
- [x] Add short notes: negation, hallucination, quantization, step limit
- [x] Add the shared expert to the 384-expert preset
- [x] Traceability record in the final report
