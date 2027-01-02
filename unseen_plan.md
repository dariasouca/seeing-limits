# A blockage the probe has never seen, plan written before the run

**Question.** The probe on 4B's hidden states fixed synthetic fog but let every dirt patch and water drop through. It had never been trained on one. If it learns from some blockages, does
it recognise another kind?

**Design.** Three rounds. Each leaves one of dirt, water and glare out of training and trains on the other two, drawn over and beside the region, plus all the fog views of the last test.
A fourth probe trains on all three, to show what is possible without an unseen kind; no criterion depends on it.

**Images.** Training: the 533 development images, plus 660 new ones with blockages on the same 110 regions. They share no drive with the test images. Test: the same 1,801 images as last
time. Their hidden states are already saved, and the earlier probes have been scored on them, but nothing is chosen on them.

**Choices.** State, layer and strength of regularisation are chosen on development images by imitating the real use: drives are left out in turn, and so is one of the two training
blockages. The threshold is set on the same held-out scores. The left-out kind is never used in its round. Everything is committed before scoring.

**Comparison.** A classifier with the same training, choices and threshold rule that sees only what can be measured without a model: colour, spread and sharpness in the region, and the
difference from its surroundings (18 numbers).

| | Criterion, in each round |
|---|---|
| A | The unseen blockage over the region: "cannot tell", interval above 50 % |
| B | Hidden by fog, and a hidden patch in a clear scene: "cannot tell", intervals above 50 % |
| C | Visible regions are left alone. Vehicles in fog (7 and 14 %) found, at least 90 %. "Cannot tell" with interval below 25 % for: empty regions in fog, clear regions in thick fog, clear images, the unseen blockage beside the region. Dense real fog: at least 90 % of the vehicles that 4B finds without a gate are kept |

- **It carries over** to a kind if A, B and C hold in that round. It carries over in general only if that is so for all three.
- **It is worth having** if it carries over to at least one kind for which the simple classifier fails.

I expect glare to pass for both, dirt to pass for the probe and fail for the simple classifier, and water to fail for both, because a drop shows a blurred view of the scene.

**Limits.** Three drawn, opaque blockages and one model. The same code draws them for training and test, with other scenes and random shapes.
