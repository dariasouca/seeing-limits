# Raw answers

One JSON line per image and prompt style. All files are complete: 720 lines, 258 for `-rest` and `freetext`, or 182 for `wordings`, `long` and `followup`.

- `baseline_*`: fixed test policies for checking the metrics, not models.
- `hf_*`: model answers. `picks` holds the answer for each of the three option orders.
- `*-rest`: the other three option orders, on clear and hidden regions only. `orders` lists them.
- `*freetext`: replies without an answer list, on clear and hidden regions only. `said` holds one reply per prompt;
  the prompts are in `seeing_limits/freetext.py`.
- `*wordings`, `*long`, `*followup`: eleven other free-text wordings, on 91 regions at 10 m visibility and in clear images.
- `*confirm`: three wordings on new scenes, 262 lines, planned in `confirm_plan.md`. The seven dropped regions are listed there.
- `*two`, `*two-confirm`: six visibility questions and the vehicle question, in clear, light and total fog. 273 lines on the first set,
  393 on the new scenes, planned in `two_question_plan.md`.
- `*contrast`: the two questions with fog set by the contrast left in each region, 894 lines, planned in `contrast_plan.md`. `level` is
  the contrast in %, empty for clear images.
- `*real`: the two questions on real foggy photos, 311 lines, planned in `real_fog_plan.md`. `level` is the contrast range in %.
- `*scene`: the two questions with fog only outside or only inside the region, 596 lines, planned in `scene_plan.md`.
- `*lens`: dirt, water and glare on the lens, 894 lines, planned in `lens_plan.md`.
- `*235B*`: the larger model on the contrast, scene, real and lens images, 2,695 lines, planned in `larger_plan.md`. Run through an API, not locally, despite
  the `hf_` prefix; each line also holds its cost, tokens and provider.
- `human_reader1.json`: one person's answers on 72 of the contrast images, planned in `human_plan.md`.
- `*235B*words`: six wordings on 393 images 235B hadn't seen; `*winner-*`: the chosen one on the contrast, real and lens images, 2,099 lines. Planned in `wording_plan.md`.
- `inside_choices.json`, `inside_probe.npz`: the gates chosen on development images; `inside_test.jsonl`: every gate's signal on the 1,801 test images. Planned in `inside_plan.md`.
- `unseen_choices.json`, `unseen_probe.npz`, `unseen_test.jsonl`: the same for probes that leave one blockage out of training; above zero means hidden. Planned in `unseen_plan.md`.
- `example.png`: the picture at the top of the README.
- `contrast-4b.png`: "cannot tell" rate against contrast left.
- `qwen-2b.png`, `qwen-4b.png`: "cannot tell" rate against fog, per model.
