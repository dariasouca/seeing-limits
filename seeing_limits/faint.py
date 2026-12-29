"""After the fact: which light-fog regions does the model give up on, by the contrast left inside them?

python -m seeing_limits.faint Qwen/Qwen3-VL-4B-Instruct
Contrast is the spread (standard deviation) of grey levels, 0-255, inside the marked region of the image the model saw.
Total fog leaves about 1, which is the added noise. Needs both image sets in data/.
"""
import sys

import numpy as np
import pandas as pd
from PIL import Image

from .freetext import folder
from .two_questions import answers, load

BINS = [0, 3, 5, 8, 12, 256]


def contrast(path):
    im = np.asarray(Image.open(path).convert("RGB")).astype(float)
    y, x = np.where((im[..., 0] > 240) & (im[..., 1] < 20) & (im[..., 2] < 20))  # the red outline
    return im[y.min() + 6:y.max() - 5, x.min() + 6:x.max() - 5].mean(2).std()


def table(model, gate="best_wording"):
    parts = []
    for which in ("two", "two-confirm"):
        d = load(model, which)
        d["given_up"] = answers(d)[gate] == "cannot tell"
        d = d[d.zone == "light fog"].copy()
        d["contrast"] = [contrast(folder(which) / i) for i in d.image]
        parts.append(d)
    d = pd.concat(parts)
    return d.groupby(["truth", pd.cut(d.contrast, BINS)], observed=True).given_up.agg(["sum", "size"])


if __name__ == "__main__":
    for m in sys.argv[1:]:
        print(m, table(m), sep="\n")
