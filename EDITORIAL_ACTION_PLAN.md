# Editorial action plan

IDs and item numbers refer to `EDITORIAL_REVIEW.md`.

## 1. Wrong or misleading (first)

- [x] SCI-01 and TEC-02: figure style must not touch KaTeX
- [x] SCI-02: doubled backslash
- [x] SCI-03 to SCI-08: wording and typesetting
- [x] VIS-01, VIS-02: no random values drawn as results
- [x] VIS-03: empty token box (the `_` mark is now shown and explained)

## 2. Low-value interaction

- [x] A static `Steps` figure for walkthroughs that only reveal fixed content
- [x] Session 1 items 1, 3, 8 to 12, 15, 18, 19, 21, 23, 27, 29, 30, 34, 36, 38, 39
- [x] Session 2 items 42 to 49, 55 to 57, 59, 62 to 65, 71 to 73
- [x] Session 3 items 75, 77, 78, 80, 81, 83 to 86, 88 to 90, 94, 96, 99, 100
- [x] Session 4 items 101, 102, 104, 106, 108 to 111, 113, 116 to 118, 120, 123, 124, 126
- [x] Session 5 items 128 to 130, 133, 135, 137, 138, 140, 143, 146 to 148
- [x] Session 6 items 156 to 158, 160, 163, 164, 166 to 168, 170, 172
- [x] TXT-05: no text left pointing at a removed control

## 3. Phones and accessibility

- [x] MOB-01: walkthrough figures (items 2, 14, 19, 24, 32, 92)
- [x] MOB-02: no broken words
- [x] MOB-03, MOB-04
- [x] A11Y-01, A11Y-02

## 4. Polish

- [x] VIS-04 to VIS-07, ANI-01, ANI-02, ANI-04, TXT-01 to TXT-04
- [ ] ANI-03: not done on purpose (see below)

## 5. Technical

- [x] TEC-01: load lessons on demand
- [x] TEC-03: remove unused code

## 6. Check

- [x] Type check, tests, production build
- [x] Every route at 1280 px and 375 px, every walkthrough step, console
- [x] Look at the new screenshots
- [x] `EDITORIAL_REVIEW_FINAL.md`

## Added during the work

- [x] Long formulas fit a phone screen (shrink a little, or split into lines)
- [x] Charts and tables fit a phone screen
- [x] Every lesson figure has a name for screen readers

## Not done, with the reason

- ANI-03: the "Finish the layer" step is the only one that highlights the
  feed-forward block of the decoder, so it stays.
