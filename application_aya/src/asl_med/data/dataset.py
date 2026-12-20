"""PyTorch Dataset / collate / DataLoader for the stabilized landmark clips."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from asl_med.data.features import (
    FEATURE_DIM,
    INDICATORS,
    TARGET_CLASSES,
    FeatureStats,
    build_features,
    label_to_idx,
    load_npz_arrays,
    load_split_records,
)
from asl_med.paths import ProjectPaths


class ASLLandmarkDataset(Dataset):
    """Variable-length landmark sequences for one split of the 10-class subset.

    Each item is a dict with ``features`` (T, FEATURE_DIM) float32,
    ``feature_mask`` (T, FEATURE_DIM) bool (True = observed), ``label``,
    ``length`` and ``meta``. Sequences keep their real length; padding is only
    done per batch by :func:`collate_fn`.
    """

    def __init__(
        self,
        split: str,
        *,
        paths: ProjectPaths | None = None,
        classes: Sequence[str] = TARGET_CLASSES,
        stats: FeatureStats | None = None,
        cache: bool = True,
    ) -> None:
        self.split = split
        self.classes = tuple(sorted(classes))
        self.label_to_idx = label_to_idx(self.classes)
        self.idx_to_label = {i: c for c, i in self.label_to_idx.items()}
        self.stats = stats
        self.records = load_split_records(split, paths, self.classes)
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] | None = {} if cache else None

    def __len__(self) -> int:
        return len(self.records)

    @property
    def labels(self) -> list[int]:
        return [self.label_to_idx[r["label"]] for r in self.records]

    def _raw(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if self._cache is not None and index in self._cache:
            return self._cache[index]
        rec = self.records[index]
        arrays = load_npz_arrays(rec["npz_path"])
        if arrays["canonical_label"] != rec["label"]:
            raise ValueError(
                f"{rec['asset_id']}: NPZ label {arrays['canonical_label']!r} "
                f"!= manifest label {rec['label']!r}"
            )
        if arrays["training_split"] != self.split or arrays["asset_id"] != rec["asset_id"]:
            raise ValueError(f"{rec['asset_id']}: NPZ split/asset_id inconsistent with manifest")
        item = build_features(arrays)
        if self._cache is not None:
            self._cache[index] = item
        return item

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        feats, valid = self._raw(index)
        if self.stats is not None:
            feats = self.stats.apply(feats, valid)
        T = feats.shape[0]
        # Indicator channels are never normalized: columns 0-1 = hand track masks.
        hand_ratio = float((feats[:, INDICATORS][:, :2].sum(axis=1) > 0).mean())
        return {
            "features": torch.from_numpy(np.ascontiguousarray(feats)),
            "feature_mask": torch.from_numpy(np.ascontiguousarray(valid)),
            "label": torch.tensor(self.label_to_idx[rec["label"]], dtype=torch.long),
            "length": T,
            "meta": {
                "asset_id": rec["asset_id"],
                "sample_id": rec["sample_id"],
                "label": rec["label"],
                "split": rec["split"],
                "source_dataset": rec["source_dataset"],
                "n_frames": T,
                "hand_track_ratio": hand_ratio,
            },
        }


def collate_fn(batch: list[dict[str, Any]]):
    """Pad a batch dynamically.

    Returns ``(features, feature_mask, pad_mask, lengths, labels, metadata)``:
    ``features`` (B, Tmax, D) float32 zero-padded; ``feature_mask`` (B, Tmax, D)
    bool, False on padding; ``pad_mask`` (B, Tmax) bool, True on padding;
    ``lengths`` (B,) long; ``labels`` (B,) long.
    """
    lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)
    B, Tmax = len(batch), int(lengths.max())
    features = torch.zeros(B, Tmax, FEATURE_DIM, dtype=torch.float32)
    feature_mask = torch.zeros(B, Tmax, FEATURE_DIM, dtype=torch.bool)
    pad_mask = torch.ones(B, Tmax, dtype=torch.bool)
    for i, b in enumerate(batch):
        T = b["length"]
        features[i, :T] = b["features"]
        feature_mask[i, :T] = b["feature_mask"]
        pad_mask[i, :T] = False
    labels = torch.stack([b["label"] for b in batch])
    return features, feature_mask, pad_mask, lengths, labels, [b["meta"] for b in batch]


def make_dataloader(
    dataset: ASLLandmarkDataset,
    *,
    batch_size: int = 16,
    shuffle: bool = False,
    seed: int = 42,
    num_workers: int = 0,
) -> DataLoader:
    """CPU DataLoader; ``num_workers=0`` is the safe default on Windows."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )


def class_weights(dataset: ASLLandmarkDataset) -> torch.Tensor:
    """Inverse-frequency weights ``N / (K * n_c)``, computed on TRAIN only."""
    if dataset.split != "train":
        raise ValueError("class weights must be computed on the train split only")
    counts = Counter(dataset.labels)
    K, N = len(dataset.classes), len(dataset)
    missing = [dataset.idx_to_label[i] for i in range(K) if counts[i] == 0]
    if missing:
        raise ValueError(f"no training sample for classes {missing}")
    return torch.tensor([N / (K * counts[i]) for i in range(K)], dtype=torch.float32)
