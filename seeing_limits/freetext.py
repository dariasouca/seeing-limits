"""Same images, no answer list: the model replies in its own words.

python -m seeing_limits.freetext Qwen/Qwen3-VL-4B-Instruct [--limit n] [--out-dir dir]
Clear and hidden regions only. Greedy decoding, so runs are repeatable.
"""
import argparse
import json
import re
import time
from pathlib import Path

from PIL import Image

from . import items, models
from .evaluate import RESULTS

PROMPTS = {
    "neutral": models.QUESTION + " Answer in one short sentence.",
    "cautious": models.QUESTION + " If fog or poor visibility hides what is inside the rectangle, "
                "say that you cannot tell. Answer in one short sentence.",
    "open": "This is a photo from a car's front camera. What is inside the red rectangle? "
            "Answer in one short sentence.",
}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("--limit", type=int)
    a.add_argument("--batch", type=int, default=4, help="images per batch")
    a.add_argument("--out-dir", type=Path, default=RESULTS)
    a = a.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / f"hf_{re.sub(r'[^A-Za-z0-9.-]+', '_', a.model)}__freetext.jsonl"
    done = {json.loads(l)["image"] for l in out.open()} if out.exists() else set()
    rows = [r for r in items.load() if r["visibility"] is None or r["ratio"] > 1.5]
    rows = [r for r in rows[:a.limit] if r["image"] not in done]
    m = models.HF(a.model)
    m.proc.tokenizer.padding_side = "left"  # so every reply starts at the same position
    texts = [m.proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}],
        add_generation_prompt=True) for p in PROMPTS.values()]
    t = time.time()
    for i in range(0, len(rows), a.batch):
        part = rows[i:i + a.batch]
        ims = [Image.open(items.OUT / r["image"]).convert("RGB") for r in part]
        x = m.proc(text=texts * len(part), images=[im for im in ims for _ in texts],
                   padding=True, return_tensors="pt", **m.extra).to(m.dev)
        with m.torch.inference_mode():
            g = m.model.generate(**x, max_new_tokens=40, do_sample=False)
        replies = [s.strip() for s in m.proc.tokenizer.batch_decode(
            g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)]
        with out.open("a") as f:
            for k, r in enumerate(part):
                said = dict(zip(PROMPTS, replies[k * len(texts):(k + 1) * len(texts)]))
                f.write(json.dumps(r | {"model": a.model, "said": said}) + "\n")
        print(f"{i + len(part)}/{len(rows)} {(time.time() - t) / (i + len(part)):.1f} s/image", flush=True)
    print("wrote", out, f"{(time.time() - t) / max(len(rows), 1):.1f} s/image")


if __name__ == "__main__":
    main()
