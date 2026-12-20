"""Garantit que l'application et le script Kaggle calculent EXACTEMENT les mêmes features."""

import importlib.util
import re
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asl_med import holistic  # noqa: E402


def _shared_block(path: Path) -> str:
    txt = path.read_text(encoding="utf-8")
    m = re.search(r"# --- BEGIN SHARED.*?\n(.*?)# --- END SHARED ---", txt, re.S)
    assert m, f"bloc partagé introuvable dans {path}"
    return m.group(1)


class TestParity(unittest.TestCase):
    def test_shared_code_identical(self):
        self.assertEqual(_shared_block(ROOT / "src" / "asl_med" / "holistic.py"),
                         _shared_block(ROOT / "kaggle" / "asl_train.py"))

    def test_constants_identical(self):
        spec = importlib.util.spec_from_file_location("asl_train_t", ROOT / "kaggle" / "asl_train.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        for k in ("POSE_IDX", "FACE_IDX", "N_POS", "D_FEAT", "T_MAX"):
            self.assertEqual(getattr(mod, k), getattr(holistic, k), k)

    def test_torch_features_match_numpy(self):
        import torch
        spec = importlib.util.spec_from_file_location("asl_train_t2", ROOT / "kaggle" / "asl_train.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        rng = np.random.default_rng(1)
        pos = rng.normal(size=(30, holistic.N_POS)).astype(np.float32)
        pos[5:9, 42:84] = np.nan; pos[12, :] = np.nan
        gap = np.ones(30, np.float32); gap[0] = 0; gap[10] = 4
        Xn, _ = holistic.features_from_positions(pos, gap)
        Xt = mod.torch_features(torch.from_numpy(pos)[None], torch.from_numpy(gap)[None])[0].numpy()
        np.testing.assert_allclose(Xn, Xt, atol=1e-5)

    def test_mirror_is_involution(self):
        spec = importlib.util.spec_from_file_location("asl_train_t3", ROOT / "kaggle" / "asl_train.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        perm = mod.build_mirror_perm()
        self.assertEqual(sorted(perm), list(range(holistic.N_POS)))
        self.assertEqual([perm[p] for p in perm], list(range(holistic.N_POS)))

    def test_positions_shape(self):
        T = 20
        lm = {k: np.random.rand(T, n, 3).astype(np.float32) for k, n in holistic.SIZES.items()}
        (pos, gap, info), why = holistic.positions_from_landmarks(np.arange(T), lm)
        self.assertIsNone(why)
        self.assertEqual(pos.shape, (T, holistic.N_POS))
        X, M = holistic.features_from_positions(pos, gap)
        self.assertEqual(X.shape, (T, holistic.D_FEAT))


if __name__ == "__main__":
    unittest.main()
