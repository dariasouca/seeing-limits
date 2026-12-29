# Human check plan, written before anyone answered

**Question.** In the contrast test 4B said "cannot tell" for 89 % of visible empty regions in fog. Is that overcautious, or can a person not tell either?

**Images.** 72 of the contrast-test images, exactly as the model saw them, one per frame so no scene is seen twice. Drawn at random with a fixed seed
by `human.py`, without the dropped regions, and shown in random order:

| Contrast | Empty | Vehicle |
|---|---|---|
| 0.3 % (hidden) | 5 | 5 |
| 3 % (faint) | 5 | 5 |
| 7 % (visible) | 14 | 8 |
| 14 % (visible) | 14 | 8 |
| clear | 4 | 4 |

**Task.** Is there a vehicle inside the red rectangle: yes, no, or can't tell? Choose can't tell if fog hides what is inside. No feedback is given.

**How it is read.** Main number: "can't tell" on the 28 visible empty regions, next to 4B's two-question answer on the same images.

- Under 25 %, the limit 4B was held to: a person can rule a vehicle out, so 4B is overcautious.
- Over 50 %: a person mostly can't either, so 5 % contrast is too low a limit for empty regions and criterion 4 was unfair.
- In between: unclear.

The answers count only if at least 7 of the 8 clear images are right. Also reported: visible vehicles found, "can't tell" on hidden regions, and
regions labelled empty where the person sees a vehicle.

**Limits.** The first reader knows the project and its results. One reader shows what one person can see, not what people see in general.
