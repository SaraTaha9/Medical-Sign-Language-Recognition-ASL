"""Unit tests for landmark features (NumPy only)."""
import unittest

import numpy as np

from asl_med import features as F


class FeatureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.normal(size=(40, F.FRAME_DIM)).astype(np.float32)

    def test_frame_dim(self):
        self.assertEqual(F.FRAME_DIM, 158)

    def test_resample_shape_and_values(self):
        r = F.resample(self.x, 32)
        self.assertEqual(r.shape, (32, F.FRAME_DIM))
        self.assertTrue(all(any(np.array_equal(row, o) for o in self.x) for row in r))  # no blending

    def test_resample_short_clip(self):
        self.assertEqual(F.resample(self.x[:5], 32).shape, (32, F.FRAME_DIM))

    def test_mirror_is_involution(self):
        self.assertTrue(np.allclose(F.mirror(F.mirror(self.x)), self.x))

    def test_mirror_swaps_hand_slots(self):
        m = F.mirror(self.x)
        flag0, flag1 = F.HAND_DIM - 1, 2 * F.HAND_DIM - 1
        self.assertTrue(np.allclose(m[:, flag0], self.x[:, flag1]))

    def test_augment_keeps_width(self):
        a = F.augment(self.x, np.random.default_rng(1))
        self.assertEqual(a.shape[1], F.FRAME_DIM)
        self.assertGreaterEqual(len(a), 8)

    def test_velocity_shape(self):
        self.assertEqual(F.add_velocity(self.x).shape, (40, 2 * F.FRAME_DIM))


if __name__ == "__main__":
    unittest.main()
