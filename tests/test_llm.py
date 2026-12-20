"""LLM layer tests against a local fake Anthropic-style server (no network, no key)."""
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from asl_med import llm
from asl_med.confidence import assess

REPLY = {}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers["Content-Length"]); self.server.last = json.loads(self.rfile.read(n))
        body = json.dumps({"content": [{"type": "text", "text": REPLY["text"]}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a): pass


VOCAB = ["HEADACHE", "DIZZY", "MEDICINE", "PAIN", "BLOOD", "HURT", "ALLERGY", "SICK"]
OBS = [{"label": "HEADACHE", "confidence": 0.8, "top3": [["HEADACHE", .8], ["PAIN", .1], ["DIZZY", .1]]},
       {"label": "DIZZY", "confidence": 0.6, "top3": [["DIZZY", .6], ["SICK", .3], ["PAIN", .1]]}]


class LLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        os.environ.update(ASL_LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY="test",
                          ASL_LLM_BASE_URL=f"http://127.0.0.1:{cls.srv.server_port}")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        for k in ("ASL_LLM_PROVIDER", "ANTHROPIC_API_KEY", "ASL_LLM_BASE_URL"):
            os.environ.pop(k, None)

    def test_compose_ok(self):
        REPLY["text"] = '```json\n{"sentence":"I have a headache and I feel dizzy.","alternatives":[],"confidence":0.82,' \
                        '"clarifying_question":"Did it start today?","replacements":[],"reasoning":"x"}\n```'
        r = llm.compose_sentence(OBS)
        self.assertTrue(r.used_llm); self.assertAlmostEqual(r.llm_confidence, 0.82)
        self.assertIn("system", self.srv.last)

    def test_invalid_replacement_is_rejected(self):
        REPLY["text"] = '{"sentence":"I am in pain.","confidence":0.9,"replacements":[{"recognised":"DIZZY","replaced_by":"BLOOD"}]}'
        r = llm.compose_sentence(OBS)
        self.assertEqual(r.corrected, []); self.assertLessEqual(r.llm_confidence, 0.4); self.assertTrue(r.warnings)

    def test_valid_replacement_is_kept(self):
        REPLY["text"] = '{"sentence":"x","confidence":0.7,"replacements":[{"recognised":"DIZZY","replaced_by":"SICK"}]}'
        self.assertEqual(llm.compose_sentence(OBS).corrected, [("DIZZY", "SICK")])

    def test_plan_filters_invented_signs_and_function_words(self):
        REPLY["text"] = json.dumps({"sentences": [
            {"kind": "yes_no_question", "signs": [{"type": "spell", "value": "you"}, {"type": "sign", "value": "HEADACHE"},
                                                  {"type": "sign", "value": "TELEPORT"}]},
            {"kind": "yes_no_question", "signs": [{"type": "sign", "value": "DIZZY"}]},
            {"kind": "statement", "signs": [{"type": "spell", "value": "any"}, {"type": "spell", "value": "appendicitis"}]}],
            "negated": False, "notes": ""})
        p = llm.plan_signs("Do you have a headache? Are you dizzy? You may have appendicitis.", VOCAB)
        self.assertTrue(p.used_llm)
        self.assertEqual(p.glosses, ["HEADACHE", "DIZZY"])
        self.assertEqual(p.unmappable, ["appendicitis"])          # 'you' and 'any' are never spelled
        self.assertEqual(p.render_items(spell=True), ["§yes_no_question", "HEADACHE", "§yes_no_question", "DIZZY",
                                                      "§statement", "SPELL:APPENDICITIS"])
        self.assertTrue(any("TELEPORT" in w for w in p.warnings))

    def test_spelled_word_keeps_its_position(self):
        REPLY["text"] = json.dumps({"sentences": [{"kind": "statement", "signs": [
            {"type": "spell", "value": "penicillin"}, {"type": "sign", "value": "ALLERGY"}]}]})
        p = llm.plan_signs("penicillin allergy", VOCAB)
        self.assertEqual(p.render_items(), ["§statement", "SPELL:PENICILLIN", "ALLERGY"])

    def test_user_sentence_rule_based(self):
        p = llm.plan_signs("Do you have a headache? Are you dizzy? Do you take any medicine?", VOCAB, use_llm=False)
        self.assertFalse(p.used_llm)
        self.assertEqual(p.glosses, ["HEADACHE", "DIZZY", "MEDICINE"])
        self.assertEqual(p.unmappable, [])
        self.assertEqual([x.kind for x in p.sentences], ["yes_no_question"] * 3)

    def test_wh_question_and_spell_order_rule_based(self):
        p = llm.plan_signs("Where does it hurt? Any allergy to penicillin?", VOCAB, use_llm=False)
        self.assertEqual(p.render_items(), ["§wh_question", "HURT", "§yes_no_question", "ALLERGY", "SPELL:PENICILLIN"])

    def test_llm_omission_is_flagged(self):
        REPLY["text"] = json.dumps({"sentences": [{"kind": "statement", "signs": [{"type": "sign", "value": "PAIN"}]}]})
        p = llm.plan_signs("pain and blood", VOCAB)
        self.assertTrue(any("left out" in w and "BLOOD" in w for w in p.warnings))

    def test_forced_word_is_spelled_in_place_rule_based(self):
        p = llm.plan_signs("Ahmed has a headache", VOCAB, use_llm=False, force_spell=("ahmed",))
        self.assertEqual(p.render_items(), ["§statement", "SPELL:AHMED", "HEADACHE"])

    def test_forced_word_dropped_by_llm_falls_back(self):
        REPLY["text"] = json.dumps({"sentences": [{"kind": "statement", "signs": [{"type": "sign", "value": "HEADACHE"}]}]})
        p = llm.plan_signs("Ahmed has a headache", VOCAB, force_spell=("ahmed",))
        self.assertIn("AHMED", " ".join(p.render_items())); self.assertFalse(p.used_llm)

    def test_max_spell_zero_and_describe_when_disabled(self):
        p = llm.plan_signs("You may have appendicitis", VOCAB, use_llm=False, max_spell=0)
        self.assertEqual(p.unmappable, [])
        q = llm.plan_signs("You may have appendicitis", VOCAB, use_llm=False)
        self.assertIn("appendicitis", q.describe(spell=False)); self.assertIn("spell(appendicitis)", q.describe(spell=True))

    def test_spelling_limit(self):
        REPLY["text"] = json.dumps({"sentences": [{"kind": "statement", "signs": [
            {"type": "spell", "value": w} for w in ("aaaa", "bbbb", "cccc", "dddd")]}]})
        self.assertEqual(len(llm.plan_signs("x", VOCAB).unmappable), 3)

    def test_garbage_reply_falls_back(self):
        REPLY["text"] = "sorry, I cannot do that"
        r = llm.compose_sentence(OBS)
        self.assertFalse(r.used_llm); self.assertIn("headache", r.sentence.lower())

    def test_no_provider_fallback(self):
        os.environ["ASL_LLM_PROVIDER"] = "none"
        try:
            r = llm.compose_sentence(OBS)
            self.assertFalse(r.used_llm); self.assertTrue(r.warnings)
        finally:
            os.environ["ASL_LLM_PROVIDER"] = "anthropic"


class OpenAITests(unittest.TestCase):
    """OpenAI-compatible chat/completions format against a fake server."""

    @classmethod
    def setUpClass(cls):
        class OH(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers["Content-Length"]); self.server.last = json.loads(self.rfile.read(n))
                self.server.auth = self.headers.get("Authorization")
                body = json.dumps({"choices": [{"message": {"content": REPLY["text"]}}]}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a): pass

        cls.srv = HTTPServer(("127.0.0.1", 0), OH)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.saved = {k: os.environ.get(k) for k in ("ASL_LLM_PROVIDER", "OPENAI_API_KEY", "ASL_LLM_BASE_URL", "ANTHROPIC_API_KEY")}
        os.environ.pop("ANTHROPIC_API_KEY", None); os.environ.pop("ASL_LLM_PROVIDER", None)
        os.environ.update(OPENAI_API_KEY="sk-test", ASL_LLM_BASE_URL=f"http://127.0.0.1:{cls.srv.server_port}")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        for k, v in cls.saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_autodetect_and_request_format(self):
        self.assertEqual(llm.provider(), "openai")
        REPLY["text"] = '{"sentence":"I have a headache.","confidence":0.8,"replacements":[]}'
        r = llm.compose_sentence(OBS)
        self.assertTrue(r.used_llm); self.assertEqual(r.sentence, "I have a headache.")
        self.assertEqual(self.srv.auth, "Bearer sk-test")
        self.assertEqual(self.srv.last["response_format"], {"type": "json_object"})

    def test_diagnose_ok(self):
        REPLY["text"] = '{"ok": true}'
        ok, msg = llm.diagnose()
        self.assertTrue(ok, msg)


class DiagnoseTests(unittest.TestCase):
    def test_unreachable_ollama_gives_fix(self):
        saved = {k: os.environ.get(k) for k in ("ASL_LLM_PROVIDER", "OLLAMA_HOST")}
        os.environ.update(ASL_LLM_PROVIDER="ollama", OLLAMA_HOST="http://127.0.0.1:9")
        try:
            ok, msg = llm.diagnose()
            self.assertFalse(ok); self.assertIn("OLLAMA_HOST 0.0.0.0", msg)
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


class FallbackTests(unittest.TestCase):
    """Ollama selected but dead -> falls back to the OpenAI key; model names never leak across providers."""

    def setUp(self):
        class OH(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers["Content-Length"]); self.server.last = json.loads(self.rfile.read(n))
                body = json.dumps({"choices": [{"message": {"content": '{"ok": true}'}}]}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a): pass

        self.srv = HTTPServer(("127.0.0.1", 0), OH)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.keys = ("ASL_LLM_PROVIDER", "ASL_LLM_MODEL", "OLLAMA_HOST", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                     "ASL_LLM_BASE_URL", "ASL_LLM_FALLBACK", "ASL_LLM_MODEL_OPENAI")
        self.saved = {k: os.environ.get(k) for k in self.keys}
        for k in self.keys:
            os.environ.pop(k, None)
        os.environ.update(ASL_LLM_PROVIDER="ollama", ASL_LLM_MODEL="llama3.1", OLLAMA_HOST="http://127.0.0.1:9",
                          OPENAI_API_KEY="sk-test", ASL_LLM_BASE_URL=f"http://127.0.0.1:{self.srv.server_port}")

    def tearDown(self):
        self.srv.shutdown()
        for k, v in self.saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_fallback_to_openai_and_model_not_leaked(self):
        self.assertEqual(llm.candidates(), ["ollama", "openai"])
        self.assertEqual(llm.chat_json("s", "u"), {"ok": True})
        self.assertEqual(llm.last_provider(), "openai")
        self.assertEqual(self.srv.last["model"], "gpt-4o-mini")      # NOT llama3.1

    def test_ollama_alone_reports_error(self):
        os.environ.pop("OPENAI_API_KEY")
        with self.assertRaises(RuntimeError) as cm:
            llm.chat_json("s", "u")
        self.assertIn("ollama", str(cm.exception))

    def test_diagnose_explains_why_ollama_is_first(self):
        ok, msg = llm.diagnose()
        self.assertTrue(ok); self.assertIn("unset ASL_LLM_PROVIDER", msg); self.assertIn("[openai] OK", msg)


class ConfidenceTests(unittest.TestCase):
    def test_levels(self):
        hi = [{"label": "PAIN", "confidence": 0.95}, {"label": "BLOOD", "confidence": 0.9}]
        self.assertEqual(assess(hi, 0.9).level, "HIGH")
        self.assertEqual(assess(hi, 0.55).level, "MEDIUM")
        self.assertEqual(assess(hi, 0.3).level, "LOW")
        self.assertEqual(assess([{"label": "UNCERTAIN", "confidence": 0.3}], None).level, "LOW")
        self.assertEqual(assess([], None).level, "LOW")
        self.assertEqual(assess(hi, 0.95, n_corrected=1).level, "MEDIUM")


if __name__ == "__main__":
    unittest.main()
