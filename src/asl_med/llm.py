"""LLM reasoning layer (optional, pluggable, no extra pip packages).

Two jobs
--------
1. ``compose_sentence``  sign -> text : isolated recognised signs (+ their top-3
   alternatives and confidences) -> the most plausible full sentence, with
   alternatives, a self-assessed confidence and a clarifying question.
2. ``plan_signs``        text -> sign : any sentence -> an ordered list of signs
   that EXIST in our library, plus the medical terms that have no sign
   (those can be fingerspelled).

Providers (environment variables)
---------------------------------
ASL_LLM_PROVIDER = anthropic | openai | ollama | none
    default: anthropic if ANTHROPIC_API_KEY is set, else openai if OPENAI_API_KEY is set, else none
    (Ollama is never chosen automatically: set ASL_LLM_PROVIDER=ollama)
ANTHROPIC_API_KEY / OPENAI_API_KEY, ASL_LLM_MODEL
    defaults: claude-haiku-5-5 | gpt-4o-mini | llama3.1
ASL_LLM_BASE_URL   override the API base (OpenAI-compatible servers, tests)
OLLAMA_HOST        default http://host.docker.internal:11434
ASL_LLM_TIMEOUT    seconds (default 40; 180 for ollama because the first call loads the model)

With provider "none" everything falls back to the rule-based code, so the app
always works offline.  The LLM can only *reorganise* what was recognised; its
output is validated and anything it invents is flagged and ignored.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from asl_med.medical_nlp import glosses_to_text, text_to_glosses



# ----------------------------------------------------------------- providers
def provider() -> str:
    p = os.environ.get("ASL_LLM_PROVIDER", "").lower().strip()
    if p in {"anthropic", "openai", "ollama", "none"}:
        return p
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "openai" if os.environ.get("OPENAI_API_KEY") else "none"


def _timeout(p: str | None = None) -> float:
    try:
        return float(os.environ["ASL_LLM_TIMEOUT"])
    except (KeyError, ValueError):
        return 180.0 if (p or provider()) == "ollama" else 40.0


def _has_key(p: str) -> bool:
    return bool(os.environ.get({"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(p, ""), ""))


def candidates() -> list[str]:
    """Providers to try in order: the selected one, then any other provider that has an API key.

    Ollama is only used if it was selected explicitly (ASL_LLM_PROVIDER=ollama) or listed in ASL_LLM_FALLBACK.
    """
    first = provider()
    if first == "none":
        return []
    extra = [x.strip() for x in os.environ.get("ASL_LLM_FALLBACK", "").split(",") if x.strip()]
    order = [first] + [p for p in ("anthropic", "openai") if _has_key(p)] + extra
    return list(dict.fromkeys(p for p in order if p in {"anthropic", "openai", "ollama"}))


def _model(p: str, default: str) -> str:
    """ASL_LLM_MODEL_<PROVIDER> wins; the generic ASL_LLM_MODEL only applies to the selected provider
    (so a fallback to OpenAI never receives an Ollama model name)."""
    specific = os.environ.get(f"ASL_LLM_MODEL_{p.upper()}")
    if specific:
        return specific
    return (os.environ.get("ASL_LLM_MODEL") if p == provider() else None) or default


_LAST_USED: str | None = None


def last_provider() -> str:
    """Provider that actually answered the most recent call (differs from provider() after a fallback)."""
    return _LAST_USED or provider()


def available() -> bool:
    return provider() != "none"


def _post(url: str, headers: dict, body: dict, timeout: float | None = None) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout or _timeout()) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:  # keep the server's explanation (bad key, unknown model, quota...)
        detail = exc.read().decode(errors="replace")[:200]
        raise RuntimeError(f"HTTP {exc.code} from {url.split('/v1')[0].split('/api')[0]}: {detail}") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise RuntimeError(f"cannot reach {url.split('/v1')[0].split('/api')[0]} ({getattr(exc, 'reason', exc)})") from None


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise ValueError(f"no JSON object in LLM reply: {text[:120]!r}")
    return json.loads(text[start : end + 1])


def chat_json(system: str, user: str, max_tokens: int = 700) -> dict:
    """Ask the selected provider; if it fails, transparently try the other configured ones."""
    global _LAST_USED
    errors = []
    for p in candidates() or ["none"]:
        for attempt in (1, 2):
            try:
                out = _chat_json_with(p, system, user, max_tokens)
                _LAST_USED = p
                return out
            except Exception as exc:
                msg = str(exc)
                # Ollama often drops the very first request while the model loads: retry once
                if attempt == 1 and p == "ollama" and ("closed" in msg or "timed out" in msg):
                    import time
                    time.sleep(3)
                    continue
                errors.append(f"{p}: {msg[:160]}")
                break
    raise RuntimeError(" | ".join(errors) or "no LLM provider configured")


def _chat_json_with(p: str, system: str, user: str, max_tokens: int) -> dict:
    t = _timeout(p)
    if p == "anthropic":
        base = os.environ.get("ASL_LLM_BASE_URL", "https://api.anthropic.com")
        out = _post(
            f"{base}/v1/messages",
            {"x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""), "anthropic-version": "2023-06-01",
             "content-type": "application/json"},
            {"model": _model("anthropic", "claude-haiku-5-5"),
             "max_tokens": max_tokens, "system": system, "messages": [{"role": "user", "content": user}]}, t,
        )
        return _extract_json("".join(b.get("text", "") for b in out.get("content", [])))
    if p == "openai":
        base = os.environ.get("ASL_LLM_BASE_URL", "https://api.openai.com")
        out = _post(
            f"{base}/v1/chat/completions",
            {"Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", ""), "content-type": "application/json"},
            {"model": _model("openai", "gpt-4o-mini"),
             "temperature": 0, "max_tokens": max_tokens, "response_format": {"type": "json_object"},
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}, t,
        )
        return _extract_json(out["choices"][0]["message"]["content"])
    if p == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://host.docker.internal:11434")
        out = _post(f"{host}/api/chat", {"content-type": "application/json"},
                    {"model": _model("ollama", "llama3.1"),
                     "stream": False, "format": "json", "options": {"temperature": 0},
                     "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}, t)
        return _extract_json(out["message"]["content"])
    raise RuntimeError(f"unknown or unconfigured LLM provider: {p}")


# ------------------------------------------------------- sign -> sentence
@dataclass
class SentenceResult:
    sentence: str
    alternatives: list[str] = field(default_factory=list)
    llm_confidence: float | None = None  # self-assessed by the LLM, 0-1 (NOT a calibrated probability)
    clarifying_question: str = ""
    reasoning: str = ""
    corrected: list[tuple[str, str]] = field(default_factory=list)  # (recognised, replaced_by)
    used_llm: bool = False
    warnings: list[str] = field(default_factory=list)


SENTENCE_SYSTEM = """You help a hearing doctor understand a deaf patient who signed ISOLATED medical signs.
A classifier recognised the signs in order. For each sign you get the top-3 candidates with probabilities.

Rules (patient safety first):
- Use ONLY the information in the recognised signs. Never add symptoms, body parts, durations, severity,
  negation, diagnoses or medications that were not signed.
- You may replace a sign by one of ITS OWN listed top-3 alternatives only if that makes the whole message
  clearly more coherent, and you must report every replacement.
- Write the interpretation in the first person as the patient would say it, in simple English.
- If the signs do not form a coherent message, say so and keep confidence low.
- Provide up to 2 alternative readings, and one short yes/no clarifying question the doctor should ask.
- 'confidence' is your 0-1 judgement of how likely the main sentence matches the patient's intent given the evidence.
Reply with ONE JSON object only:
{"sentence": str, "alternatives": [str], "confidence": float, "clarifying_question": str,
 "replacements": [{"recognised": str, "replaced_by": str}], "reasoning": str}"""


def compose_sentence(observations: list[dict], context: str = "") -> SentenceResult:
    """observations: [{"label": "PAIN", "confidence": 0.73, "top3": [["PAIN", .73], ...]}, ...]"""
    labels = [o["label"] for o in observations if o["label"] != "UNCERTAIN"]
    n_unc = len(observations) - len(labels)
    fallback = SentenceResult(sentence=glosses_to_text(labels) or "(no sign recognised with enough confidence)")
    if n_unc:
        fallback.sentence += f" [+{n_unc} sign(s) not recognised]"
    if not observations:
        return fallback
    if not available():
        fallback.warnings.append("No LLM configured: showing the plain list of recognised signs.")
        return fallback
    payload = {"recognised_signs_in_order": [
        {"sign": o["label"], "probability": round(float(o["confidence"]), 3),
         "top3": [[c, round(float(s), 3)] for c, s in o.get("top3", [])]} for o in observations],
        "setting": context or "medical consultation"}
    try:
        out = chat_json(SENTENCE_SYSTEM, json.dumps(payload))
    except Exception as exc:  # network, quota, bad JSON ... never break the app
        fallback.warnings.append(f"LLM unavailable ({type(exc).__name__}: {str(exc)[:80]}); showing recognised signs only.")
        return fallback

    res = SentenceResult(sentence=str(out.get("sentence", "")).strip() or fallback.sentence, used_llm=True,
                         alternatives=[str(a) for a in out.get("alternatives", [])][:2],
                         clarifying_question=str(out.get("clarifying_question", "")),
                         reasoning=str(out.get("reasoning", "")))
    try:
        res.llm_confidence = min(1.0, max(0.0, float(out.get("confidence"))))
    except (TypeError, ValueError):
        res.warnings.append("LLM gave no usable confidence; treated as low.")
        res.llm_confidence = 0.0
    # validate replacements: must come from that sign's own top-3
    allowed = {o["label"]: {c for c, _ in o.get("top3", [])} for o in observations}
    for r in out.get("replacements", []) or []:
        a, b = str(r.get("recognised", "")), str(r.get("replaced_by", ""))
        if b in allowed.get(a, set()):
            res.corrected.append((a, b))
        else:
            res.warnings.append(f"Ignored an invalid LLM replacement {a}->{b} (not in that sign's top-3).")
            res.llm_confidence = min(res.llm_confidence or 0.0, 0.4)
    return res


# ------------------------------------------------------- text -> signs
@dataclass
class PlanSentence:
    kind: str  # yes_no_question | wh_question | statement | command
    items: list[tuple[str, str]] = field(default_factory=list)  # ("sign", GLOSS) | ("spell", word)


@dataclass
class SignPlan:
    sentences: list[PlanSentence] = field(default_factory=list)
    notes: str = ""
    negated: bool = False
    used_llm: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def glosses(self) -> list[str]:          # all vocabulary signs, in order
        return [v for s in self.sentences for t, v in s.items if t == "sign"]

    @property
    def unmappable(self) -> list[str]:       # words that need fingerspelling, in order
        return [v for s in self.sentences for t, v in s.items if t == "spell"]

    def render_items(self, spell: bool = True) -> list[str]:
        """Flat ordered list for ``sign_render.render_sentence``: '§kind' markers, GLOSS, 'SPELL:WORD'."""
        out: list[str] = []
        for s in self.sentences:
            items = [(t, v) for t, v in s.items if t == "sign" or spell]
            if items:
                out.append("§" + s.kind)
                out += [v if t == "sign" else "SPELL:" + v.upper() for t, v in items]
        return out

    def describe(self, spell: bool = True) -> str:
        """Readable sequence. With spell=False the words that WOULD be spelled are still listed as 'no sign'."""
        marks = {"yes_no_question": "?", "wh_question": "WH?", "command": "!", "statement": ""}
        parts = []
        for s in self.sentences:
            txt = " ".join(v if t == "sign" else (f"spell({v})" if spell else f"~{v}~(no sign)") for t, v in s.items)
            if txt:
                parts.append(txt + (f" [{marks[s.kind]}]" if marks.get(s.kind) else ""))
        return "  |  ".join(parts)


PLAN_SYSTEM = """You prepare what a doctor says so it can be shown as a sequence of signs to a deaf ASL-signing patient.
You may ONLY use signs from the given VOCABULARY (exact spelling). Work sentence by sentence, KEEPING THE ORDER of the doctor's sentences.

For every sentence output its kind and its signs in the order they should be signed:
- kind: "yes_no_question" (e.g. "Do you have a headache?"), "wh_question" (what/where/when/how...), "statement" or "command".
- Questions are marked by the kind itself, so DO NOT add signs for question words or for do/have/are/any.
- ASL order: topic first, then comment (symptom/body part before its description or request).
- Pronouns and function words (you, I, the, any, have, take, do ...) have no sign here: OMIT them. NEVER spell them.
- One sign per medical concept: nauseous -> SICK, throwing up -> VOMIT, chest pain -> HEART + PAIN, drug/pills -> MEDICINE.
- If an important medical word has no vocabulary sign (e.g. appendicitis, penicillin), put it in the sentence as
  {"type":"spell","value":"appendicitis"} at the position where it occurs. Spell at most MAX_SPELLED_WORDS words in total, medical nouns only; words listed in
  MUST_SPELL_WHERE_THEY_OCCUR (names, drugs) must be spelled at the position where they occur.
- "negated": true if any sentence contains a negation (no, not, never) that signs cannot express.

Example. Input: "Do you have a headache? Where does it hurt? You may have appendicitis."
Output: {"sentences":[{"kind":"yes_no_question","signs":[{"type":"sign","value":"HEADACHE"}]},
 {"kind":"wh_question","signs":[{"type":"sign","value":"HURT"}]},
 {"kind":"statement","signs":[{"type":"spell","value":"appendicitis"}]}],"negated":false,"notes":""}
Reply with ONE JSON object only, same schema."""

_KINDS = {"yes_no_question", "wh_question", "statement", "command"}


def _rule_plan(text: str, vocabulary: list[str], force: frozenset[str] = frozenset()) -> SignPlan:
    from asl_med.medical_nlp import parse_ordered

    parsed = parse_ordered(text, force)
    vocab = set(vocabulary)
    plan = SignPlan(negated=parsed.negated)
    for sent in parsed.sentences:
        ps = PlanSentence(sent.kind)
        for t, v in sent.items:
            if t == "sign" and v in vocab:
                ps.items.append(("sign", v))
            elif t == "sign":                     # known medical concept without a sign (e.g. DENTIST)
                ps.items.append(("spell", v.lower()))
            else:
                ps.items.append(("spell", v))
        if ps.items:
            plan.sentences.append(ps)
    return plan


def _cap_spelling(plan: SignPlan, limit: int = 3, keep: frozenset[str] = frozenset()) -> None:
    n = 0
    for s in plan.sentences:
        kept = []
        for t, v in s.items:
            if t == "spell" and v not in keep:  # words the user explicitly asked to spell are never dropped
                n += 1
                if n > limit:
                    plan.warnings.append(f"Not spelled (limit {limit} words): {v}")
                    continue
            kept.append((t, v))
        s.items = kept


def plan_signs(text: str, vocabulary: list[str], use_llm: bool = True, max_spell: int = 3,
               force_spell: tuple[str, ...] = ()) -> SignPlan:
    """Ordered sign plan. ``force_spell``: words (names, drugs...) that must be fingerspelled where they occur."""
    from asl_med.medical_nlp import is_spellable

    force = frozenset(w.strip().lower() for w in force_spell if w.strip().isalpha())
    rule = _rule_plan(text, vocabulary, force)
    _cap_spelling(rule, max_spell, force)
    if not (use_llm and available()):
        return rule
    try:
        payload = {"VOCABULARY": vocabulary, "text": text, "MAX_SPELLED_WORDS": max_spell}
        if force:
            payload["MUST_SPELL_WHERE_THEY_OCCUR"] = sorted(force)
        out = chat_json(PLAN_SYSTEM, json.dumps(payload), max_tokens=700)
    except Exception as exc:
        rule.warnings.append(f"LLM unavailable ({str(exc)[:90]}); used rule-based mapping.")
        return rule
    vocab = set(vocabulary)
    plan = SignPlan(negated=bool(out.get("negated", False)) or rule.negated, used_llm=True, notes=str(out.get("notes", "")))
    for raw in out.get("sentences", []) or []:
        kind = raw.get("kind") if raw.get("kind") in _KINDS else "statement"
        ps = PlanSentence(kind)
        for it in raw.get("signs", []) or []:
            t, v = str(it.get("type", "")).lower(), str(it.get("value", "")).strip()
            if t == "sign" and v.upper() in vocab:
                ps.items.append(("sign", v.upper()))
            elif t == "sign":
                plan.warnings.append(f"Ignored sign the LLM invented (not in the library): {v}")
            elif t == "spell" and (is_spellable(v) or v.lower() in force):
                ps.items.append(("spell", v.lower()))
            elif t == "spell":
                plan.warnings.append(f"Not spelling '{v}' (function word / not a medical term).")
        if ps.items:
            plan.sentences.append(ps)
    _cap_spelling(plan, max_spell, force)
    lost = sorted(w for w in force if w in rule.unmappable and w not in plan.unmappable)
    if lost:  # the LLM dropped a word the user insisted on: trust the deterministic plan instead
        rule.warnings += plan.warnings + [f"LLM omitted the words to spell ({', '.join(lost)}); used rule-based mapping."]
        return rule
    if not plan.sentences:
        rule.warnings += plan.warnings + ["LLM returned no valid sign; used rule-based mapping."]
        return rule
    missed = [g for g in rule.glosses if g not in plan.glosses]
    if missed:  # safety net: the rules saw a medical sign that the LLM left out
        plan.warnings.append("The LLM left out: " + ", ".join(dict.fromkeys(missed)) + " (check the sequence).")
    return plan


# ------------------------------------------------------------- diagnostics
def _diagnose_one(p: str) -> tuple[bool, list[str]]:
    lines = []
    if p == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://host.docker.internal:11434")
        model = _model("ollama", "llama3.1")
        lines.append(f"[ollama] host={host} model={model}")
        try:
            with urllib.request.urlopen(f"{host}/api/tags", timeout=8) as r:
                tags = [m["name"] for m in json.loads(r.read().decode()).get("models", [])]
        except Exception as exc:
            return False, lines + [
                f"[ollama] cannot reach it ({type(exc).__name__}: {exc}).",
                "  Fix (Windows): PowerShell `setx OLLAMA_HOST 0.0.0.0`, quit Ollama from the tray icon, start it again,",
                "  allow the firewall prompt. Test: curl http://host.docker.internal:11434/api/tags"]
        lines.append("[ollama] models pulled: " + (", ".join(tags) or "none"))
        if not any(t == model or t.split(":")[0] == model.split(":")[0] for t in tags):
            return False, lines + [f"[ollama] model '{model}' is not pulled: `ollama pull {model}` or set ASL_LLM_MODEL_OLLAMA to a name above."]
    else:
        env = "ANTHROPIC_API_KEY" if p == "anthropic" else "OPENAI_API_KEY"
        lines.append(f"[{p}] model={_model(p, 'claude-haiku-5-5' if p == 'anthropic' else 'gpt-4o-mini')} {env} set={_has_key(p)}")
    try:
        import time
        t0 = time.time()
        out = _chat_json_with(p, 'Reply with the JSON object {"ok": true} and nothing else.', "ping", 30)
        return True, lines + [f"[{p}] OK - answered in {time.time() - t0:.1f}s: {out}"]
    except Exception as exc:
        msg, hint = str(exc), ""
        if "401" in msg or "403" in msg:
            hint = "  The key was rejected: check it is correct and exported in THIS terminal."
        elif "429" in msg or "insufficient_quota" in msg:
            hint = "  Quota/billing problem: API usage is billed separately from a ChatGPT/Claude chat subscription."
        elif "404" in msg:
            hint = "  Unknown model name: set ASL_LLM_MODEL_" + p.upper() + " to a model this account can use."
        elif p == "ollama" and ("closed" in msg or "reset" in msg.lower()):
            hint = ("  Ollama accepted the connection but dropped the request: the model most likely failed to load\n"
                    "  (not enough free RAM). On Windows run `ollama run " + _model("ollama", "llama3.1") + " hi`; if it crashes, use a\n"
                    "  smaller model: `ollama pull llama3.2:3b` then `export ASL_LLM_MODEL_OLLAMA=llama3.2:3b`.\n"
                    "  Log: %LOCALAPPDATA%\\Ollama\\server.log")
        elif "timed out" in msg:
            hint = "  Timed out: the first Ollama call loads the model (slow). Retry, or use a smaller model / set ASL_LLM_TIMEOUT=300."
        return False, lines + [f"[{p}] FAILED: {msg}" + ("\n" + hint if hint else "")]


def diagnose() -> tuple[bool, str]:
    """Connection test of every configured provider, with the reason each one is (not) used."""
    sel = os.environ.get("ASL_LLM_PROVIDER", "")
    head = [f"ASL_LLM_PROVIDER={sel or '(not set)'}  ANTHROPIC_API_KEY set={_has_key('anthropic')}  "
            f"OPENAI_API_KEY set={_has_key('openai')}", f"selected provider: {provider()}   order tried: {candidates() or 'none'}"]
    if sel == "ollama" and (_has_key("openai") or _has_key("anthropic")):
        head.append("NOTE: ASL_LLM_PROVIDER=ollama is set in this shell, which is why Ollama is tried first. "
                    "Run `unset ASL_LLM_PROVIDER` to use your API key first.")
    order = candidates()
    if not order:
        return False, "\n".join(head + ["No LLM configured. Set ANTHROPIC_API_KEY or OPENAI_API_KEY, or ASL_LLM_PROVIDER=ollama, "
                                       "in the SAME terminal before launching."])
    ok_any, lines = False, []
    for p in order:
        ok, l = _diagnose_one(p)
        ok_any, lines = ok_any or ok, lines + l
    verdict = ("RESULT: at least one provider works - the app will use it (others act as fallback)." if ok_any
               else "RESULT: no provider works - the app uses rule-based fallbacks.")
    return ok_any, "\n".join(head + lines + [verdict])
