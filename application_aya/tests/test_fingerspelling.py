"""Fingerspelling (animation générée + traduction par règles). Autonome : bibliothèque de signes synthétique."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asl_med.fs_motion import LH, POSE, RH, Speller, valid_word
from asl_med.gloss_english import english_to_glosses, gloss_label, is_spellable


class FakeLib:
    """Imite un NpzFile : un signe de repos (mains en bas) et un signe à main droite."""

    def __init__(self):
        rest = np.full((4, 543, 3), np.nan, np.float32)
        rng = np.random.default_rng(0)
        rest[:, :468, :2] = 0.5 + 0.05 * rng.standard_normal((4, 468, 2))
        pose = {0: (0.5, 0.35), 11: (0.7, 0.6), 12: (0.3, 0.6), 13: (0.75, 0.8), 14: (0.25, 0.8), 15: (0.78, 0.95), 16: (0.22, 0.95)}
        for i, (x, y) in pose.items():
            rest[:, POSE + i, :2], rest[:, POSE + i, 2] = (x, y), 0.0
        hand = np.full((6, 543, 3), np.nan, np.float32)
        hand[:] = rest[:1]
        hand[:, RH : RH + 21, :2] = 0.3 + 0.01 * np.arange(21)[None, :, None]
        hand[:, RH : RH + 21, 2] = 0.0
        self._d = {"rest": rest, "hello": hand}
        self.files = list(self._d)

    def __getitem__(self, k):
        return self._d[k]


def letters_file(tmp: Path) -> Path:
    rng = np.random.default_rng(1)
    local = rng.standard_normal((26, 21, 3)).astype(np.float32) * 0.5
    local[:, 0] = 0
    p = tmp / "letters.npz"
    np.savez(p, names=np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")), local=local)
    return p


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.sp = Speller(FakeLib(), {}, letters_file(Path(cls.tmp.name)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_shape_and_layout(self):
        m = self.sp.word_motion("HELLO")
        self.assertEqual(m.shape[1:], (543, 3))
        self.assertTrue(np.isfinite(m[:, RH : RH + 21]).all())      # right hand always present
        self.assertTrue(np.isnan(m[:, LH : LH + 21]).all())          # left hand never drawn
        self.assertTrue(np.isfinite(m[:, POSE + 16]).all() and np.isfinite(m[:, POSE + 14]).all())

    def test_starts_and_ends_at_rest_and_is_raised_in_between(self):
        m = self.sp.word_motion("AB")
        y_start, y_mid, y_end = m[0, POSE + 16, 1], m[len(m) // 2, POSE + 16, 1], m[-1, POSE + 16, 1]
        self.assertLess(y_mid, y_start - 0.2)   # wrist raised (y grows downward)
        self.assertGreater(y_end, y_mid + 0.2)  # and lowered again

    def test_length_grows_with_letters_and_double_letters_bounce(self):
        self.assertGreater(len(self.sp.word_motion("ABCDE")), len(self.sp.word_motion("ABC")))
        self.assertGreater(len(self.sp.word_motion("LL")), len(self.sp.word_motion("LA")) - 4)

    def test_validation(self):
        self.assertTrue(valid_word("penicillin"))
        for bad in ("", "A", "AB1", "x" * 17, "two words", None):
            self.assertFalse(valid_word(bad))
            with self.assertRaises(ValueError):
                self.sp.word_motion(bad or "")

    def test_deterministic(self):
        np.testing.assert_array_equal(self.sp.word_motion("DOSE"), self.sp.word_motion("DOSE"))


class GlossTests(unittest.TestCase):
    VOC = ["pain", "head", "water", "drink", "not", "please", "where"]

    def test_spelled_word_keeps_its_position(self):
        r = english_to_glosses("Please drink penicillin water", self.VOC, spell=True)
        self.assertEqual(r["glosses"], ["please", "drink", "FS_PENICILLIN", "water"])
        self.assertIn("épelé", [t["status"] for t in r["tokens"]])

    def test_off_by_default(self):
        r = english_to_glosses("penicillin", self.VOC)
        self.assertEqual(r["glosses"], [])
        self.assertEqual(r["tokens"][0]["status"], "hors_vocabulaire")

    def test_function_words_and_verbs_never_spelled(self):
        r = english_to_glosses("Do you take any thinks about stopped needs", self.VOC, spell=True)
        self.assertFalse([g for g in r["glosses"] if g.startswith("FS_")])
        for w in ("thinks", "takes", "stopped", "needs", "you", "any", "well"):
            self.assertFalse(is_spellable(w), w)
        for w in ("appendicitis", "ibuprofen", "fever"):
            self.assertTrue(is_spellable(w), w)

    def test_limit_of_three_spelled_words(self):
        r = english_to_glosses("fever nausea vomiting diarrhea cramps", self.VOC, spell=True)
        self.assertEqual(sum(g.startswith("FS_") for g in r["glosses"]), 3)

    def test_wh_word_still_last_and_label(self):
        r = english_to_glosses("Where is the fever", self.VOC + ["fever"], spell=True)
        self.assertEqual(r["glosses"][-1], "where")
        self.assertEqual(gloss_label("FS_FEVER"), "fever (épelé)")


if __name__ == "__main__":
    unittest.main()
