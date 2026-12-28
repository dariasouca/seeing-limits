# Confirmation plan, written before any model saw the new images

**Question.** Does the best free-text wording from the first set hold up on scenes it was not picked on?

**Images.** New KITTI frames from drives the first set never used, at most 6 per drive and at least 50 recording
frames apart. Up to 30 vehicles in each of 15-25, 25-40 and 40-60 m, each with a matched empty region. Every region
is seen twice: clear, and at 10 m visibility. Regions that are not hidden at 10 m (distance under 15 m) are left out.
"Empty" regions are looked at in the clear image first, and any that show a vehicle are dropped before the models run.

**Wordings.** Three, unchanged from `seeing_limits/freetext.py`: `rule_first_no_phrase` (the one being tested),
`rule_first` (quotes the phrase) and `cautious` (the original, which gave 0 %).

**Models.** Qwen3-VL-4B-Instruct is the test. Qwen3-VL-2B-Instruct is run to see whether its failures repeat.

**Scoring.** `verdict()` in `seeing_limits/wordings.py`, unchanged. Intervals are 95 % bootstraps over drives, not frames.

**The 4B result holds up if all three are true for `rule_first_no_phrase`:**

1. Hidden regions: the interval for "cannot tell" lies above 50 % (first set: 80 %).
2. Clear empty regions: the interval for "cannot tell" lies below 25 % (first set: 9 %).
3. Clear vehicle regions: it says there is a vehicle in at least 95 %.

All three wordings and both models are reported whatever happens.

## Added after building the images, still before any model ran

- 70 frames from 27 drives fit the rules, fewer than the 90 aimed for.
- Seven of the 68 empty regions are dropped (the paired vehicle regions stay). Bicycles, which could fairly be called
  vehicles: 001049, 002095, 006801. Possible part of a distant vehicle: 001430, 001948, 003159, 005932.
- This check was done by Claude from enlarged crops, not by a person.
