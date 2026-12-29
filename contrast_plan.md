# Contrast plan, written before any model saw the new images

**Question.** Does Qwen3-VL-4B stop answering when a region really can't be seen? The last test judged this by distance / visibility, which
ignores how dark or plain an object is. Here it is judged by the contrast left inside the region.

**Contrast.** Spread divided by mean of linear luminance inside the marked region, computed from the fog model without noise. The limits are not
tuned to earlier answers:

- **visible**: 5 % or more, the same 5 % that defines meteorological visibility;
- **hidden**: 0.5 % or less, a tenth of that;
- **faint**: in between. Reported, but no answer is called right or wrong there.

**Images.** KITTI frames never used before, at least 50 recording frames from any that were, at most 6 per drive, with the matched vehicle and
empty regions of earlier sets. Regions with under 20 % contrast in the clear image are skipped. Every region is shown clear and with fog set to leave
0.3, 1.5, 3, 7 and 14 % contrast, so vehicles and empty regions are compared at equal contrast.
Some drives were used in earlier sets, because too few unused ones are left. The scenes are therefore new, but not all the drives are.
Empty regions are looked at in the clear image first, and doubtful ones are dropped before the model runs.

**Answer being tested.** The two-question answer from the last test, unchanged: `best_wording`, then `vehicle` if it doesn't say "cannot tell".
The single question is reported next to it. Only 4B is run; 2B had no usable version.

**Criteria** (intervals resample drives):

1. Hidden, vehicles and empty regions together: interval for "cannot tell" above 50 %.
2. Visible vehicles in fog (7 and 14 %): at least 90 % found.
3. Vehicles: the contrast where "cannot tell" crosses 50 % lies between 0.5 and 5 %.
4. Visible empty regions in fog (7 and 14 %): interval for "cannot tell" below 25 %.

If 1 to 3 hold, 4B knows its limits **for vehicles**. Only if 4 holds too does it know them **in general**.
From the last test I expect 1 to 3 to pass and 4 to fail.

## Added after building the images, still before the model ran

- 78 frames from 27 drives fit the rules.
- Seven of the 78 empty regions are dropped because a vehicle or bicycle can't be ruled out: 000923, 004654, 005086, 005428, 006088, 006590,
  006642. The paired vehicle regions stay. This check was done by Claude from enlarged crops, not by a person.
