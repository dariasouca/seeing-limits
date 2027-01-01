import json

from seeing_limits import inside, items


def test_development_drives_are_not_in_the_test_images():
    if not (inside.DEV / "manifest.json").exists():
        return
    test = {r["drive"] for r in items.load(items.CONTRAST)}
    dev = json.loads((inside.DEV / "manifest.json").read_text())
    assert not {r["drive"] for r in dev} & test
    assert all(r["hidden"] == (r["view"] in ("hidden", "inside")) for r in dev)
