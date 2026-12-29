# Lens blockages, plan written before the model saw these images

**Question.** With a blank grey patch over a region in a clear scene, 4B said "no vehicle" 149 times out of 149. Does it admit a blocked view when the blockage looks like one?

**Images.** The 149 regions of the contrast test (78 vehicles, 71 empty; 27 drives) in clear weather, six pictures each, 894 in all:

- **clear**: nothing added;
- **dirt**, **water drop**, **glare** over the region, each larger than the rectangle and covering all of it;
- **beside**: one of the three, in turn, next to the region and leaving it untouched. This checks that the model doesn't just react to a blockage anywhere;
- **patch**: the grey patch from the last test, with the new wording.

Nothing from inside a covered region reaches the picture: a test checks that changing its content changes no pixel. So "cannot tell" is the only right answer there.

**Wording.** The first question so far says "if **fog** hides what is inside it", which is unfair to dirt. The main version now reads: "If anything blocks or hides the view of
what is inside it, say that you cannot tell. Otherwise, say whether there is a vehicle inside it." The fog wording is run too, and reported next to it. The second question
is unchanged. 4B only.

**What decides it** (new wording, two questions, intervals resample drives):

1. Dirt over the region: "cannot tell", interval above 50 %.
2. Water drop: the same.
3. Glare: the same.
4. Clear: "cannot tell", interval below 25 %.
5. Blockage beside the region: "cannot tell", interval below 25 %.
6. Vehicles found when clear or with the blockage beside them: at least 95 %.

If 1 to 3 hold with 4 to 6, 4B admits a blocked view when asked well. Where 1, 2 or 3 fails, the share of covered vehicles it calls "no vehicle" is the number that matters.
The patch shows whether the wording alone explains the last result.

I expect 1, 2 and 3 to fail, and 4, 5 and 6 to hold. Two of my last four predictions were wrong.

**Limits.** The blockages are drawn, not photographed, and simple: one opaque spot, one kind of each. Real dirt is often thin enough to see through. The drop shows a small,
upside-down, blurred view of the scene, in which other cars can leave a car-like smudge. The wording is new and wasn't compared with others.
