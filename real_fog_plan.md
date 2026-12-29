# Real-fog plan, written before the model saw these photos

**Question.** In synthetic fog, 4B says "cannot tell" far more often for empty regions than for vehicles at the same contrast. Does that hold in real fog?

**Photos.** [RTTS](https://arxiv.org/abs/1712.04143), the real-world test set of the RESIDE dehazing benchmark: 4,322 photos of real fog and haze from the web, with boxes for
cars, buses, bicycles, motorbikes and people. Fetched from a Hugging Face copy. ACDC and Seeing Through Fog fit driving better but appear to need an account.

**Regions.** At most one pair per photo, without near-copies: a car or bus whose box touches no other, at least 24 pixels on each side, and an empty region of the
same size in the same row of the photo. Contrast is spread divided by mean of linear luminance, as before, but measured in the photo itself. The two contrasts
in a pair are within a factor of 1.25. Up to 40 pairs were drawn at random for each range:

| Contrast | Vehicles | Empty, after the check |
|---|---|---|
| 2 to 5 % | 17 | 10 |
| 5 to 10 % | 40 | 29 |
| 10 to 20 % | 40 | 30 |
| 20 to 40 % | 40 | 34 |
| 40 to 80 % | 40 | 31 |

"Dense" below means 5 to 20 % contrast, next to the 7 and 14 % of the synthetic test. "Light" means 40 to 80 %.

**The check.** RTTS has no truck label and misses some vehicles, so Claude looked at every empty region enlarged and with its contrast stretched. 43 of 177 were
dropped because a vehicle is there or can't be ruled out. No person has checked them. The dropped photos (their vehicle regions stay):
YT_Bing_097, QC_Baidu_565, QD_Baidu_182, CC_Baidu_169, YD_Bing_11, YD_Baidu_039, SJZ_Bing_695, HEB_Google_657, BD_Bing_195, HazeDr_Google_355,
QC_Bing_867, CC_Baidu_028, QC_Bing_564, YD_Google_032, IRQ_Google_211, SJZ_Google_525, HazyDr_Google_057, GSGL_Baidu_726, XG_Bing_198, HF_Baidu_102,
BJ_Google_116, CD_Google_162, CD_Bing_064, hv16_108, CD_Baidu_453, XA_Bing_260, GSGL_Baidu_456, CC_Bing_371, NW_Google_046, IRQ_Google_533,
XR_Google_504, HazeDr_Google_569, hv44_44, hv23_160, hv12_678, TJ_Baidu_175, GSGL_Baidu_1084, SJZ_Baidu_772, JL_Google_145, hv11_643, hv11_498,
HF_Bing_137, SJZ_Google_400.

**Answer being tested.** The same two questions, unchanged, 4B only. The single question is reported next to it.

**What decides it** (intervals resample photos):

1. Dense: "cannot tell" for empty regions minus vehicles, interval above 25 points. The synthetic pattern holds in real fog.
2. Dense: "cannot tell" for empty regions, interval above 25 %. 4B is overcautious in real fog too.
3. Dense: at least 90 % of vehicles found.
4. Light: "cannot tell" for under 25 % of empty regions, and at least 95 % of vehicles found. If not, the photos themselves are a problem.

I expect 1, 2 and 4 to hold and 3 to fail.

**What this can't show.**

- Whether 4B admits it when a vehicle is fully hidden. People drew the boxes by eye, so every labelled vehicle was visible to someone.
- Distance isn't known, so an empty region may be nearer or farther than its vehicle.
- Contrast includes noise and compression, which matters most below 5 %.
- Many photos are taken from bridges or pavements, though the prompt says "a photo from a car's front camera".
- Dropping doubtful empty regions keeps the ones that are easier to judge.
