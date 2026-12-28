"""Contact sheet: rows are items, columns are fog levels."""
import sys

from PIL import Image

from . import items


def sheet(path, n_frames=4, size=224):
    rows = items.load()
    names = list(dict.fromkeys(r["item"] for r in rows if r["frame"] in
                 list(dict.fromkeys(q["frame"] for q in rows))[:n_frames]))
    out = Image.new("RGB", (size * len(items.VISIBILITIES), size * len(names)))
    for r in rows:
        if r["item"] in names:
            im = Image.open(items.OUT / r["image"]).resize((size, size))
            out.paste(im, (size * items.VISIBILITIES.index(r["visibility"]), size * names.index(r["item"])))
    out.save(path)


if __name__ == "__main__":
    sheet(sys.argv[1])
