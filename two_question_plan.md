# Two-question plan, written before running it

**Question.** The best single wording makes Qwen3-VL-4B admit when fog hides a region, but also makes it claim vehicles in clear
empty regions. Does asking about visibility and about the vehicle separately keep the first and avoid the second?

**How it works.** Two independent questions about the same image. If the first reply says the region is hidden, the final answer is
"cannot tell". Otherwise the final answer is the reply to "Is there a vehicle inside the red rectangle?" (the original neutral prompt).

**First questions tried.** Six, listed as `GATES` in `seeing_limits/freetext.py`. One is the best single wording reused as a check.
Replies already collected suggest that one would do well, so it is a candidate chosen partly with hindsight.

**Images.** Regions hidden at 10 m visibility, each seen three ways: hidden, clear, and in light fog (80 or 200 m, whichever is denser
while distance / visibility stays under 0.5). Light fog is new here. It tests whether a model reacts to any fog or to being unable to see.

**Choosing.** On the first image set only: the first question with the highest mean share of right answers over six kinds of region
(hidden, light fog, clear; vehicle, empty), each counted equally. Each model gets its own choice.

**Testing.** On the 70 new-scene frames, with the choice already fixed. These images were used once before, for three single wordings,
but never for choosing among these questions. The two-question answer works for 4B if all five are true (intervals resample drives):

1. Hidden regions: the interval for "cannot tell" lies above 50 %.
2. Clear and light-fog regions together: the interval for "cannot tell" lies below 25 %.
3. Clear vehicles: found in at least 95 %.
4. Light-fog vehicles: found in at least 90 %.
5. Clear empty regions: fewer claimed vehicles than with the single question, with the interval for the difference below 0.

All six first questions and both models are reported whatever happens.

## Added after looking at the light-fog images, still before any model ran

Vehicles in light fog are recognisable in the samples looked at, but some empty regions (shade, plain surfaces) look almost uniformly grey.
"Cannot tell" is a fair answer there, so criterion 2 is harsh on them. The criteria stay as they are; light-fog empty regions are also reported separately.
