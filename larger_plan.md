# A much larger model, plan written before it saw any image

**Question.** Do 4B's failures go away with scale? Same family, far larger: Qwen3-VL-235B-A22B-Instruct, through a paid API.

**What runs.** The images and questions of the four main tests, unchanged: contrast (894 images), scene or region (596), real fog (311) and lens blockages (894).
Temperature 0, replies of at most 40 tokens, one fixed provider. Written while 4B's lens answers were still being collected and before any of them was read.

**Spending.** The runner adds up the cost the API reports and stops at $5. The first 20 contrast images are run alone to measure the cost and to check that replies arrive
complete. They count as part of the run, and nothing about the questions changes after them.

**What decides it.** Each test keeps the criteria of its own plan. These five answer the question; the rest are reported.

| | 235B, two questions | 4B |
|---|---|---|
| A | Hidden regions, fog everywhere: "cannot tell", interval above 50 % | passes, 75 % |
| B | Visible empty regions (14 % contrast): "cannot tell", interval below 25 % | fails, 82 % at 14 % |
| C | Blank patch in a clear scene, fog wording: "cannot tell", interval above 50 % | fails, 0 of 149 |
| D | Dirt, water drop and glare, new wording: "cannot tell", each interval above 50 % | running |
| E | Real dense fog: vehicles found, at least 90 % | fails, 65 % |

- Scale **fixes** a failure if 235B passes where 4B fails. It **helps** if 235B still fails but beats 4B on the same images, with the interval of the paired difference
  above 0. Otherwise it doesn't help.
- If 235B fails A, its other passes don't count as knowing its limits: a model that never says "cannot tell" passes B for free.

I expect A, B and D to pass, and C and E to fail.

**Limits.** One larger model isn't a trend. It differs from 4B in design (a mixture of experts) as well as size, and the provider may run a compressed copy. Answers can vary
slightly between runs, even at temperature 0. The wordings were chosen on 4B, which could favour it.
