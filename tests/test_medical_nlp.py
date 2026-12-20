import unittest

from asl_med.medical_nlp import glosses_to_text, text_to_glosses


class NlpTests(unittest.TestCase):
    def test_multiword_phrase_wins(self):
        self.assertEqual(text_to_glosses("I have a sore throat").glosses, ["SORE THROAT"])
        self.assertEqual(text_to_glosses("heart attack").glosses, ["HEART ATTACK"])

    def test_synonyms_and_order(self):
        r = text_to_glosses("Any medication? Are you pregnant?")
        self.assertEqual(r.glosses, ["MEDICINE", "PREGNANT"])

    def test_negation_flag_and_unknown_reported(self):
        r = text_to_glosses("No chest pain")
        self.assertTrue(r.negated)
        self.assertIn("chest", r.unknown)

    def test_inflected_function_words_are_not_spellable(self):
        from asl_med.medical_nlp import is_spellable
        for w in ("thinks", "takes", "taking", "stopped", "needs", "says", "you", "any"):
            self.assertFalse(is_spellable(w), w)
        for w in ("appendicitis", "penicillin", "fever", "ibuprofen"):
            self.assertTrue(is_spellable(w), w)

    def test_empty(self):
        self.assertEqual(text_to_glosses("").glosses, [])
        self.assertEqual(glosses_to_text([]), "")

    def test_glosses_to_text(self):
        self.assertTrue(glosses_to_text(["PAIN", "STOMACH"]).startswith("Patient reports"))


if __name__ == "__main__":
    unittest.main()
