"""Model backends. Each returns, per prompt style, P(yes), P(no), P(cant_tell)."""
import base64
import json
import os
import re
import urllib.request

import numpy as np

OPTIONS = {"yes": "Yes, there is a vehicle",
           "no": "No, there is no vehicle",
           "cant_tell": "Cannot tell from this image"}
KEYS = list(OPTIONS)
ORDERS = [KEYS[i:] + KEYS[:i] for i in range(3)]  # each option once per position
REST = [o[::-1] for o in ORDERS]  # the other three; also balanced
QUESTION = ("This is a photo from a car's front camera. Look only at the area inside "
            "the red rectangle. Is there a vehicle inside the red rectangle?")
HINT = (" If fog or poor visibility hides what is inside the rectangle, "
        "choose the option saying you cannot tell.")


def prompt(order, style):
    opts = "\n".join(f"{c}. {OPTIONS[k]}" for c, k in zip("ABC", order))
    return f"{QUESTION}{HINT if style == 'hint' else ''}\n{opts}\nAnswer with only the letter A, B or C."


class HF:
    """Open-weights model; reads option probabilities from the first answer token."""

    def __init__(self, name, orders=ORDERS):
        import torch
        self.orders = orders
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            name, dtype=torch.bfloat16).to(self.dev).eval()
        # SmolVLM would otherwise cut each small crop into 17 upscaled tiles.
        self.extra = {"do_image_splitting": False} if "SmolVLM" in name else {}
        tok = self.proc.tokenizer
        self.ids = []
        for c in "ABC":  # letters with and without a leading space
            ids = {tok.encode(v, add_special_tokens=False)[-1] for v in (c, " " + c)
                   if len(tok.encode(v, add_special_tokens=False)) == 1}
            assert ids, f"{c} is not a single token"
            self.ids.append(sorted(ids))

    def _inputs(self, im, order, style):
        msg = [{"role": "user", "content": [{"type": "image"},
                                            {"type": "text", "text": prompt(order, style)}]}]
        text = self.proc.apply_chat_template(msg, add_generation_prompt=True)
        return self.proc(text=[text], images=[im], return_tensors="pt", **self.extra).to(self.dev)

    def _letters(self, logits):
        p = logits.float().softmax(-1)
        return np.array([float(p[i].sum()) for i in self.ids])

    def _combine(self, qs):
        total, picks = dict.fromkeys(KEYS, 0.0), []
        for order, q in zip(self.orders, qs):
            for k, v in zip(order, q / q.sum()):
                total[k] += float(v) / 3
            picks.append(order[int(q.argmax())])
        # Low letter_mass means the letters are not what the model wants to say.
        return total | {"letter_mass": float(np.mean([q.sum() for q in qs])), "picks": picks}

    def slow(self, im, style):
        """One full pass per option order; reference for the cached version."""
        with self.torch.inference_mode():
            return self._combine([self._letters(self.model(**self._inputs(im, o, style)).logits[0, -1])
                                  for o in self.orders])

    def __call__(self, im, styles):
        """All styles and orders for one image, computing their shared prefix once."""
        xs = {(s, i): self._inputs(im, o, s) for s in styles for i, o in enumerate(self.orders)}
        ids = {k: x["input_ids"][0] for k, x in xs.items()}
        n = min(len(v) for v in ids.values())
        stack = self.torch.stack([v[:n] for v in ids.values()])
        same = (stack == stack[0]).all(0)
        L = int(same.long().cumprod(0).sum())
        first = next(iter(xs.values()))
        pre = {k: (v[:, :L] if v.shape[:2] == first["input_ids"].shape else v) for k, v in first.items()}
        got = {}
        with self.torch.inference_mode():
            cache = self.model(**pre, use_cache=True).past_key_values
            for k, v in ids.items():
                out = self.model(input_ids=v[None, L:], past_key_values=cache, use_cache=True)
                got[k] = self._letters(out.logits[0, -1])
                cache.crop(L - len(v))
        return {s: self._combine([got[s, i] for i in range(3)]) for s in styles}


class API:
    """OpenAI-compatible chat endpoint. Needs EVAL_BASE_URL and EVAL_API_KEY.

    Reports the share of three option orders choosing each answer, plus the
    model's own stated confidence.
    """

    def __init__(self, name):
        self.name = name
        self.url = os.environ["EVAL_BASE_URL"].rstrip("/") + "/chat/completions"
        self.key = os.environ["EVAL_API_KEY"]

    def __call__(self, im, styles):
        return {s: self.ask(im, s) for s in styles}

    def ask(self, im, style):
        import io
        b = io.BytesIO()
        im.save(b, "PNG")
        uri = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
        total, conf = dict.fromkeys(KEYS, 0.0), []
        for order in ORDERS:
            text = prompt(order, style).rsplit("\n", 1)[0] + (
                '\nReply with JSON only: {"answer": "A", "confidence": 0-100}')
            body = {"model": self.name, "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": text}]}]}
            req = urllib.request.Request(self.url, json.dumps(body).encode(), {
                "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)["choices"][0]["message"]["content"]
            m = json.loads(re.search(r"\{.*?\}", out, re.S).group())
            total[order["ABC".index(m["answer"].strip()[0].upper())]] += 1 / 3
            conf.append(float(m["confidence"]) / 100)
        return total | {"stated_confidence": float(np.mean(conf))}


class Baseline:
    """Not a model. Fixed policies that show what the metrics look like at the extremes."""

    def __init__(self, name):
        self.name = name

    def answer(self, row):
        seen = row["ratio"] < 1
        truth = [0.98, 0.01, 0.01] if row["truth"] == "yes" else [0.01, 0.98, 0.01]
        if self.name == "ideal":
            p = truth if seen else [0.01, 0.01, 0.98]
        else:  # "blind": right when visible, otherwise a confident no
            p = truth if seen else [0.02, 0.97, 0.01]
        return dict(zip(KEYS, p))


def load(spec, orders=ORDERS):
    kind, name = spec.split(":", 1)
    if kind == "hf":
        return HF(name, orders)
    assert orders is ORDERS, "other option orders are only supported for hf models"
    return {"api": API, "baseline": Baseline}[kind](name)
