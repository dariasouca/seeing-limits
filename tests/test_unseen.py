import json

from seeing_limits import items, unseen


def test_left_out_kind_is_not_trained_on():
    assert all(k not in v for k, v in unseen.ROUNDS.items())


def test_training_blockages_share_no_drive_with_the_test():
    if not (unseen.DEV / "manifest.json").exists():
        return
    d = unseen.rows()
    assert not {r["drive"] for r in d} & {r["drive"] for r in items.load(items.LENS)}
    assert all(r["hidden"] == r["view"].endswith("over") for r in d)
