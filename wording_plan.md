# Is 235B overcautious, or does it misread the question? Plan written before the run

**Question.** Told to say "cannot tell" *if fog hides* the region, 235B confirmed only 33 of 156 vehicles that are visible in fog, though it finds 148 when simply asked.
It may be reading the instruction as "if there is fog". Does a wording that rules this out fix it?

**Step 1, choose.** Six first questions (`WORDS` in `freetext.py`): the fog wording, the lens wording and four new ones. They run on the 70 frames of the second set in clear, light
and total fog, which 235B has never seen. The second question is unchanged. The winner has the highest mean share of right answers over six groups: vehicle or empty, in clear, light
and total fog. In total fog "cannot tell" is right, otherwise yes or no.

**Step 2, test.** Only the winner runs on the contrast, real-fog and lens images. If the winner is the fog wording, step 2 is not needed: no wording helped.

| | Winner on 235B, two questions | Fog wording |
|---|---|---|
| 1 | Visible vehicles in fog (7 and 14 % contrast) found, at least 90 % | 21 % |
| 2 | Hidden regions (0.3 %): "cannot tell", interval above 50 % | 79 % |
| 3 | Visible empty regions in fog (7 and 14 %): "cannot tell", interval below 25 % | 99 % |
| 4 | Dense real fog: vehicles found, at least 90 % | 18 % |
| 5 | Dirt, water drop and glare: "cannot tell", each interval above 50 % | passes, lens wording |

- **Misreading:** 1 and 2 hold. The model could do it and the instruction was the problem.
- **Overcaution:** visible vehicles found stays below 50 %. The model holds back even when told not to.
- **Both:** anything between, or 1 holds and 2 fails (it only traded one failure for the other).
- Even if 1 and 2 hold, 235B only knows its limits by this test if 3 holds too.

I expect misreading, with 3 and 4 failing.

**Spending.** At most $0.90 on top of the $0.32 already spent.

**Limits.** The contrast images were already used to judge 235B with the old wording, though not to choose this one. 235B's answers vary somewhat between runs. The new wordings are
chosen for 235B, as the old one was for 4B, so the comparison becomes each model with a wording picked for it.
