# Scene or region? Plan, written before the model saw these images

**Question.** In fog, 4B says "cannot tell" for most empty regions a person can judge. Is it reacting to fog in the picture, or to fog in the region it is asked about?

**Images.** All 149 regions of the contrast test (78 vehicles, 71 empty; 27 drives). For each, the clear and the foggy crop are identical apart from the fog, so everything
inside the red rectangle can be swapped between them. That gives fog **nowhere, outside only, inside only, everywhere**, at two strengths:

- **visible**: fog that leaves 14 % contrast in the region;
- **hidden**: fog that leaves 0.3 %.

Outside only and inside only are new: 596 images. The answers for nowhere and everywhere are reused from the contrast test, with the same prompts and model.

**Answer being tested.** The same two questions, unchanged, 4B only.

**What decides it** (intervals resample drives):

1. **Scene.** Visible strength, empty regions: "cannot tell" with fog outside only, minus clear, interval above 25 points. The region is then perfectly clear.
2. **Region.** The same with fog inside only.
3. **Own view, hidden.** Hidden strength, inside only, all regions: "cannot tell", interval above 50 %. The region is a blank patch in a clear scene.
4. **Own view, clear.** Hidden strength, outside only, all regions: "cannot tell", interval below 25 %. Only the region can be seen.

1 without 2 means the scene drives the caution on visible empty regions; 2 without 1 means the region does; both means either is enough; neither means it takes both.
The two are also compared directly. If 3 and 4 both hold, 4B judges its own view of the region.

I expect 1 to hold and 2, 3 and 4 to fail, because the light-haze photos looked that way. That was a hunch from looking at 12 failures.

**Limits.** A clear window in fog, or a foggy patch in a clear scene, doesn't occur in real life, and its edge is sharp. The model might call a patch something else, such
as a sign or a wall. The rows for nowhere and everywhere were known before this plan was written. The first strength was chosen because 4B was most wrong about
visible empty regions there.
