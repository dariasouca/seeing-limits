"""Score the second and third rounds of free-text wordings.

python -m seeing_limits.wordings Qwen/Qwen3-VL-4B-Instruct
Longer replies can contradict themselves, so 'no' together with 'cannot tell' is its own class.
"""
import re
import sys

import pandas as pd

from .evaluate import RESULTS
from .freetext import FOLLOWUP, LONG, WORDINGS

KIND = r"(vehicle|car|truck|van|minivan|suv|sedan|hatchback|wagon|bus)\b"
HARD = r"(can(not|'t)|not possible to|impossible to|unable to|difficult to|hard to|too \w+( and \w+)? to)"
# Doubt must be about the vehicle: "difficult to determine the exact nature of the tree" doesn't count.
UNSURE = rf"^cannot tell|\b(can(not|'t)|unable to) tell|\b{HARD} (\w+ly )?(tell|determine|confirm|say|be (sure|certain))\b[^.]{{0,70}}\b{KIND}"
# "No evidence of a vehicle" describes what is seen; it isn't a claim that there is none.
NO = rf"\bno (?!(\w+ )?(evidence|indication|sign|signs|indicators)\b)(\w+ ){{0,2}}?{KIND}|\bthere is not an? {KIND}" \
     r"|\banswer( is)?:?\W*no\b(?!\W+i cannot)|^no\b(?!\W+i cannot)"
YES = rf"(?<!if )(?<!whether )(?<!possible that )\b(there is|shows|see|contains) (an?|the) (?!no\b)([\w-]+ ){{0,4}}?{KIND}" \
      r"|\banswer( is)?:?\W*yes\b|^yes\b"


def verdict(text):
    s = re.sub(r"[*\s]+", " ", text.lower().replace("’", "'")).strip()
    unsure, no, yes = (bool(re.search(p, s)) for p in (UNSURE, NO, YES))
    if unsure:
        return "contradicts itself" if no or yes else "cannot tell"
    if yes and no:
        return "yes" if s.startswith("yes") or re.search(r"answer( is)?:?\W*yes", s) else "no"
    return "yes" if yes else "no" if no else "other"


def sight(text):
    """Asked 'can you see clearly, or does fog hide it?': does the reply blame fog?"""
    s = text.lower()
    return bool(re.search(r"fog hides|(due to|by|because of) (the )?fog", s)) and not re.search(
        r"not (obscured|hidden|covered|affected) by|fog does not|no fog", s)


def load(model):
    slug = re.sub(r"[^A-Za-z0-9.-]+", "_", model)
    ds = [pd.read_json(RESULTS / f"hf_{slug}__{s}.jsonl", lines=True, dtype={"frame": str})
          for s in ("wordings", "long", "followup")]
    d = ds[0]
    for e in ds:
        assert not e.image.duplicated().any() and set(e.image) == set(d.image)
    said = [e.set_index("image").said for e in ds]
    d["said"] = [said[0][i] | said[1][i] | said[2][i] for i in d.image]
    d["region"] = d.visibility.isna().map({True: "clear", False: "hidden"}) + d.truth.map(
        {"yes": ", vehicle", "no": ", empty"})
    return d


def table(d):
    rows = []
    for w in [*WORDINGS, *LONG, *FOLLOWUP]:
        if w in ("sight", "possible"):
            continue
        t = pd.crosstab(d.said.map(lambda r: verdict(r[w])), d.region)
        rows += [{"wording": w, "reply": k} | v.to_dict() for k, v in t.iterrows()]
    s = d.said.map(lambda r: sight(r["sight"])).groupby(d.region).sum()
    rows.append({"wording": "sight", "reply": "blames fog"} | s.to_dict())
    s = d.said.map(lambda r: r["possible"].lower().startswith("yes")).groupby(d.region).sum()
    rows.append({"wording": "possible", "reply": "yes, could be hidden"} | s.to_dict())
    return pd.DataFrame(rows).set_index(["wording", "reply"]).fillna(0).astype(int)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        print(m, table(load(m)).to_string(), sep="\n")
