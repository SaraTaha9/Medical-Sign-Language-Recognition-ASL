"""Phase 6 step 2: PyTorch Dataset, collate and DataLoader."""

import numpy as np
import pytest
import torch
from _synthetic import make_arrays, make_project

from asl_med.data.dataset import (
    ASLLandmarkDataset, class_weights, collate_fn, make_dataloader,
)
from asl_med.data.features import FEATURE_DIM, compute_feature_stats

CLASSES = ("PAIN", "SICK")


@pytest.fixture()
def paths(tmp_path):
    return make_project(tmp_path)


def ds(paths, split, **kw):
    return ASLLandmarkDataset(split, paths=paths, classes=CLASSES, **kw)


def test_split_sizes_and_filtering(paths):
    sizes = {s: len(ds(paths, s)) for s in ("train", "validation", "test")}
    assert sizes == {"train": 4, "validation": 2, "test": 2}   # ineligible/other class excluded


def test_splits_are_disjoint(paths):
    ids = {s: {r["asset_id"] for r in ds(paths, s).records}
           for s in ("train", "validation", "test")}
    assert not (ids["train"] & ids["validation"]) and not (ids["train"] & ids["test"])
    assert not (ids["validation"] & ids["test"])


def test_item_contract(paths):
    item = ds(paths, "train")[0]
    T = item["length"]
    assert item["features"].shape == item["feature_mask"].shape == (T, FEATURE_DIM)
    assert item["features"].dtype == torch.float32 and item["feature_mask"].dtype == torch.bool
    assert item["label"].dtype == torch.long and item["meta"]["split"] == "train"


def test_collate_padding_and_masks(paths):
    d = ds(paths, "train")
    batch = [d[i] for i in range(len(d))]
    feats, fmask, pad, lengths, labels, meta = collate_fn(batch)
    B, Tmax = len(batch), int(lengths.max())
    assert feats.shape == (B, Tmax, FEATURE_DIM) and pad.shape == (B, Tmax)
    for i, L in enumerate(lengths.tolist()):
        assert not pad[i, :L].any() and pad[i, L:].all()
        assert not feats[i, L:].any() and not fmask[i, L:].any()
    assert len(meta) == B and labels.shape == (B,)


def test_dataloader_is_seeded_and_deterministic(paths):
    d = ds(paths, "train")
    order = lambda: [m["asset_id"] for b in make_dataloader(d, batch_size=2, shuffle=True, seed=7)
                     for m in b[5]]
    assert order() == order()
    assert sorted(order()) == sorted(r["asset_id"] for r in d.records)


def test_class_weights_train_only(paths):
    w = class_weights(ds(paths, "train"))          # PAIN=3, SICK=1 -> N/(K*n)
    assert w.tolist() == pytest.approx([4 / (2 * 3), 4 / (2 * 1)])
    with pytest.raises(ValueError, match="train split only"):
        class_weights(ds(paths, "validation"))


def test_stats_fitted_on_train_are_applied_to_every_split(paths):
    train = ds(paths, "train")
    stats = compute_feature_stats(train.records)
    raw_val, norm_val = ds(paths, "validation"), ds(paths, "validation", stats=stats)
    a, b = raw_val[0], norm_val[0]
    assert torch.isfinite(b["features"]).all()
    assert not torch.equal(a["features"], b["features"])
    assert (b["features"][~b["feature_mask"]] == 0).all()      # unobserved stays 0


def test_label_mismatch_between_manifest_and_npz_is_detected(paths):
    d = ds(paths, "train")
    d.records[0] = {**d.records[0], "label": "SICK"}
    with pytest.raises(ValueError, match="label"):
        d[0]


def test_missing_npz_is_reported(paths):
    (paths.LANDMARKS_STABILIZED_DIR / "test" / "AYA000007.npz").unlink()
    with pytest.raises(FileNotFoundError):
        ds(paths, "test")
