import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asl_med.gloss_english import english_to_glosses, glosses_to_english  # noqa: E402

VOCAB = ["hello", "where", "owie", "head", "tomorrow", "DOCTOR", "MEDICINE", "not", "sick", "mom",
         "hesheit", "thankyou", "water", "drink", "PAIN", "HEADACHE", "yesterday"]


class TestGlossToEnglish(unittest.TestCase):
    def test_wh_question_moved_front(self):
        r = glosses_to_english(["owie", "where"])
        self.assertEqual(r["english"], "Where it hurts?")
        self.assertEqual(r["gloss"], "OWIE WHERE")

    def test_dedup_and_labels(self):
        r = glosses_to_english(["hello", "hello", "DOCTOR"])
        self.assertEqual(r["english"], "Hello doctor.")

    def test_empty(self):
        self.assertEqual(glosses_to_english([])["english"], "")


class TestEnglishToGloss(unittest.TestCase):
    def test_question_reordered(self):
        r = english_to_glosses("Where does it hurt?", VOCAB)
        self.assertEqual(r["glosses"][-1], "where")
        self.assertIn("owie", r["glosses"])

    def test_time_first_and_synonyms(self):
        r = english_to_glosses("Take your medication tomorrow", VOCAB)
        self.assertEqual(r["glosses"][0], "tomorrow")
        self.assertIn("MEDICINE", r["glosses"])

    def test_pointing_pronouns_flagged_not_invented(self):
        r = english_to_glosses("I have a headache", VOCAB)
        self.assertEqual(r["glosses"], ["HEADACHE"])
        self.assertTrue(any("pointage" in w.lower() for w in r["warnings"]))

    def test_dosage_warning(self):
        r = english_to_glosses("Take 500 mg", VOCAB)
        self.assertTrue(any("dosage" in w.lower() for w in r["warnings"]))

    def test_out_of_vocabulary_kept_out(self):
        r = english_to_glosses("pneumonia", VOCAB)
        self.assertEqual(r["glosses"], [])
        self.assertEqual(r["tokens"][0]["status"], "hors_vocabulaire")

    def test_negation(self):
        r = english_to_glosses("I am not sick", VOCAB)
        self.assertIn("not", r["glosses"]); self.assertIn("sick", r["glosses"])


if __name__ == "__main__":
    unittest.main()
