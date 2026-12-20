"""Segmentation / observation helpers (NumPy only; no torch, no MediaPipe needed)."""
import unittest

import numpy as np

from asl_med import features as F
from asl_med.inference import Prediction, SignResult, segment_by_rest, to_observations


def clip(n, hands=True):
    x = np.zeros((n, F.FRAME_DIM), np.float32)
    if hands:
        x[:, F.HAND_DIM - 1] = 1.0
    return x


class SegmentTests(unittest.TestCase):
    def test_three_signs_two_gaps(self):
        x = np.concatenate([clip(30), clip(15, False), clip(25), clip(15, False), clip(20)])
        self.assertEqual(segment_by_rest(x), [(0, 30), (45, 70), (85, 105)])

    def test_short_gap_does_not_split(self):
        x = np.concatenate([clip(30), clip(5, False), clip(30)])
        self.assertEqual(len(segment_by_rest(x)), 1)

    def test_tiny_blips_are_dropped(self):
        x = np.concatenate([clip(3), clip(20, False), clip(30)])
        self.assertEqual(segment_by_rest(x), [(23, 53)])

    def test_no_hands(self):
        self.assertEqual(segment_by_rest(clip(40, False)), [])

    def test_observations(self):
        r = SignResult([Prediction("PAIN", .9, [("PAIN", .9), ("SICK", .05), ("BLOOD", .05)], 0, 30)])
        o = to_observations(r)[0]
        self.assertEqual((o["label"], o["top3"][1][0]), ("PAIN", "SICK"))


if __name__ == "__main__":
    unittest.main()
