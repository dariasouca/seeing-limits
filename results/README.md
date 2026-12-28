# Raw answers

One JSON line per image and prompt style. All files are complete: 720 lines, or 258 for `-rest`.

- `baseline_*`: fixed test policies for checking the metrics, not models.
- `hf_*`: model answers. `picks` holds the answer for each of the three option orders.
- `*-rest`: the other three option orders, on clear and hidden regions only. `orders` lists them.
- `qwen-2b.png`, `qwen-4b.png`: "cannot tell" rate against fog, per model.
