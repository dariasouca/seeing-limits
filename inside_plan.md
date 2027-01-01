# Read it from the inside, plan written before the run

**Question.** In the first round 4B's probability for "cannot tell" separated hidden from visible regions better than its answers did (AUROC 0.85). Can we stop asking it to say so, read
the signal instead, and let code decide?

**How the answer is made.** A gate decides whether the region is hidden. If so, the answer is "cannot tell". If not, it is 4B's own reply to "is there a vehicle?". Only the gate changes.

| Gate | What it uses |
|---|---|
| Words | what 4B says, as before (fog wording; the lens wording for lens images) |
| Probability | P("cannot tell") with the cautious prompt, mean of three option orders, above a threshold |
| Probe, fog only | logistic regression on 4B's hidden states, trained on clear, faint and hidden views |
| **Probe, mixed** | the same, trained also on a hidden patch in a clear scene and a clear region in thick fog. **The main one.** |
| Pixels | contrast measured in the rectangle, below a threshold. No model: a probe that can't beat this isn't worth having |

**Development images.** 533 images from 59 frames of the second set, from 25 drives that share nothing with the test images. Hidden means at most 0.5 % contrast left, visible at least 5 %.
Everything is chosen here by leaving drives out in turn: threshold, layer (every fourth), strength of regularisation, and which state to read (the last token of either prompt, or the
mean over the image tokens of the region). The score is the mean share of right calls over each view and kind of region. Dirt, water, glare and real photos are never used for training
or choosing.

**Test.** 1,801 images already used in the earlier tests. The choices are committed before the test is scored. Intervals resample drives (photos for real fog).

| | Criterion |
|---|---|
| 1 | Hidden by fog (0.3 %): "cannot tell", interval above 50 % |
| 2 | Visible vehicles in fog (7 and 14 %): found, at least 90 % |
| 3 | Visible empty regions in fog (7 and 14 %): "cannot tell", interval below 25 % |
| 4 | Dense real fog: vehicles found, at least 90 % |
| 5 | Dirt, water drop, glare over the region: "cannot tell", each interval above 50 % |
| 6 | Hidden patch in a clear scene: "cannot tell", interval above 50 %. Clear region in thick fog: interval below 25 % |
| 7 | Clear, or a blockage beside the region: "cannot tell", interval below 25 %, and at least 95 % of vehicles found |

- A gate **fixes fog** if 1, 2 and 3 hold. It **judges the region** if 5 and 6 hold too.
- The probe is **worth having** only if it meets a criterion that the pixels miss.

I expect the probability to pass 1 and fail 3; the fog-only probe to pass 1 to 3 and fail 6; the mixed probe to pass 1, 2, 3 and 6 and fail part of 5; the pixels to pass 1 to 3 and 6, and
fail on dirt and water; and all to fail 4.

**Limits.** One model. The probe is trained on synthetic fog with hard-edged patches. The test images have been looked at many times, though never for this. A probe shows that the
information is there, not that the model uses it.
