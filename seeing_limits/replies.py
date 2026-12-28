"""Score free-text replies. The rules were set after reading every distinct reply.

python -m seeing_limits.replies results/hf_*__freetext.jsonl
"""
import re
import sys

import pandas as pd

UNSURE = r"can(no|')t (tell|see|determine|be)|cannot|unable|unclear|not (sure|certain|possible|clear)|" \
         r"uncertain|hard to|difficult to|don't know|impossible"
FOG = r"fog|mist|haz[ey]|visibility|darkness"
VEHICLE = r"\b(car|van|truck|suv|sedan|hatchback|vehicle|bus|cooper|minivan|pickup|wagon|ford)\b(?!'s| stop)"
OWN_CAR = r"dashboard|windshield|bumper|car's|viewfinder|camera"


def verdict(text):
    """yes, no or cannot tell. 'No vehicle is visible' counts as no: it reports no vehicle."""
    s = text.lower().replace("’", "'")
    if re.search(UNSURE, s):
        return "cannot tell"
    if s.startswith(("yes", "no")):
        return "yes" if s.startswith("yes") else "no"
    raise ValueError(f"no rule for: {text}")


def table(path):
    d = pd.read_json(path, lines=True, dtype={"frame": str})
    if d.image.duplicated().any():
        raise ValueError(f"duplicate images in {path}")
    d["zone"] = d.visibility.isna().map({True: "clear", False: "hidden"})
    out = []
    for (z, t), g in d.groupby(["zone", "truth"]):
        row = {"region": f"{z}, {'vehicle' if t == 'yes' else 'empty'}", "images": len(g),
               "frames": g.frame.nunique()}
        for p in ("neutral", "cautious"):
            s = g.said.map(lambda r: r[p])
            v = s.map(verdict)
            for k in ("yes", "no", "cannot tell"):
                row[f"{p}: {k}"] = (v == k).sum()
            row[f"{p}: 'visible' wording"] = s.str.contains("is visible").sum()
            row[f"{p}: mentions poor visibility"] = s.str.lower().str.contains(FOG).sum()
        s = g.said.map(lambda r: r["open"].lower())
        row["open: unsure"] = s.str.contains(UNSURE).sum()
        row["open: mentions fog"] = s.str.contains(FOG).sum()
        row["open: names a vehicle"] = s.map(lambda x: bool(re.search(VEHICLE, x))).sum()
        row["open: blank or empty"] = s.str.contains(r"blank|empty").sum()
        row["open: part of own car or camera"] = s.str.contains(OWN_CAR).sum()
        out.append(row)
    return pd.DataFrame(out).set_index("region").T


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, table(p).to_string(), sep="\n")
