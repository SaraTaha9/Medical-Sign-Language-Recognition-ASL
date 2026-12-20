"""Traduction probabiliste assistée par Claude (API Anthropic), dans les deux sens.

Rôle de Claude : choisir, parmi ce que le système a RÉELLEMENT reconnu ou peut RÉELLEMENT
signer, l'interprétation la plus plausible, et dire avec quelle confiance. Il ne voit jamais
la vidéo et n'invente aucun signe :

* ASL -> anglais : pour chaque signe, Claude reçoit le top-k du modèle de reconnaissance
  (et les mots épelés décodés, le cas échéant). Il propose jusqu'à 3 phrases anglaises en
  indiquant quel candidat il retient à chaque position. Le serveur VÉRIFIE que chaque choix
  figure bien dans le top-k, puis calcule :
    - p_reco  = produit des probabilités du modèle pour les choix retenus (mesuré) ;
    - plaus   = plausibilité estimée par Claude (estimation, pas une mesure) ;
    - p_rel   = p_reco x plaus, normalisé sur les propositions (classement relatif).
* anglais -> ASL : Claude reformule la phrase avec le vocabulaire signable (ordre ASL,
  synonymes, paraphrases). Tout signe hors vocabulaire est rejeté par le serveur et
  remplacé par une épellation. Claude fournit aussi la rétro-traduction (ce que la suite
  de signes dit réellement), pour que le médecin voie toute perte de sens.

Clé API : variable d'environnement ANTHROPIC_API_KEY, ou fichier %USERPROFILE%/.anthropic/api_key
(créé par l'utilisateur, jamais versionné). Sans clé, l'application garde les règles locales.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Iterable

MODEL = os.environ.get("ASL_LLM_MODEL", "claude-opus-5-5")
KEY_FILE = Path.home() / ".anthropic" / "api_key"
_client = None
_client_error: str | None = None


def client():
    """Client Anthropic paresseux ; None (+ raison) si SDK ou clé absents."""
    global _client, _client_error
    if _client is not None:
        return _client
    try:
        import anthropic
    except ImportError:
        _client_error = "SDK anthropic non installé (pip install anthropic)"
        return None
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key and KEY_FILE.is_file():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        _client_error = f"Clé API absente : définir ANTHROPIC_API_KEY ou créer {KEY_FILE}"
        return None
    _client = anthropic.Anthropic(api_key=key, timeout=60.0, max_retries=2)
    _client_error = None
    return _client


def status() -> dict:
    c = client()
    return {"available": c is not None, "model": MODEL, "reason": _client_error}


def _call(system: str, user: str, schema: dict, max_tokens: int = 4000) -> dict:
    """Appel Messages API avec sortie JSON contrainte par schéma."""
    import anthropic

    c = client()
    if c is None:
        raise RuntimeError(_client_error or "Claude indisponible")
    try:
        resp = c.beta.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # si un filtre de sécurité refuse, le serveur relance sur un autre modèle
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        )
    except anthropic.AuthenticationError as e:
        raise RuntimeError("Clé API Anthropic refusée") from e
    except anthropic.RateLimitError as e:
        raise RuntimeError("Limite de débit Anthropic atteinte, réessayer") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError("Pas de connexion à l'API Anthropic") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Erreur API Anthropic ({e.status_code}) : {e.message}") from e
    if resp.stop_reason == "refusal":
        raise RuntimeError("Requête refusée par le modèle")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("Réponse tronquée (max_tokens)")
    text = next(b.text for b in resp.content if b.type == "text")
    out = json.loads(text)
    out["_model"] = resp.model
    out["_usage"] = {"in": resp.usage.input_tokens, "out": resp.usage.output_tokens}
    return out


def _clamp01(x) -> float:
    try:
        return min(1.0, max(0.0, float(x)))
    except (TypeError, ValueError):
        return 0.0


# =========================================================================== ASL -> anglais
SYS_ASL2EN = """You are the language layer of an ASL (American Sign Language) medical interpreter used between a deaf patient and a doctor.
A sign recognizer watched the patient sign, one isolated sign at a time. For each position you receive the recognizer's top candidates (ASL glosses with probabilities). Some positions may instead be a fingerspelled word, given as candidate letter strings with scores.

Your job: infer what the patient most plausibly meant, in natural English, and say how plausible each reading is.

Rules (patient safety):
- At each position pick exactly one of the listed candidates, or "SKIP" when every candidate is implausible in context. Never use a gloss that is not listed at that position.
- Do not add content (symptoms, body parts, durations, doses, negations, people) that no chosen candidate expresses. You may add function words, pronouns implied by context, tense from time signs, and turn ASL word order into English order (WH-signs at the end of ASL questions; time signs first).
- Prefer the recognizer's higher-probability candidates unless context clearly favours another one.
- Return 1 to 3 distinct readings, best first. "plausibility" is your estimate (0-1) that this reading is what the patient meant, given the candidates and the medical context; readings' plausibilities need not sum to 1.
- If the input is too ambiguous to translate safely, still give your best readings but lower their plausibility and explain briefly in "note".
Glosses are lower-case everyday words (GISLR vocabulary) or UPPER-CASE medical signs; "hesheit" = he/she/it, "weus" = we/us, "minemy" = my/mine, "haveto" = have to, "owie" = it hurts."""

SCHEMA_ASL2EN = {
    "type": "object",
    "properties": {
        "readings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "english": {"type": "string"},
                    "choices": {"type": "array", "items": {"type": "string"},
                                "description": "one entry per position: the chosen candidate exactly as listed, or SKIP"},
                    "plausibility": {"type": "number"},
                },
                "required": ["english", "choices", "plausibility"],
                "additionalProperties": False,
            },
        },
        "note": {"type": "string"},
    },
    "required": ["readings", "note"],
    "additionalProperties": False,
}


def asl_to_english(positions: list[dict], context: str = "") -> dict:
    """positions : [{"type": "sign", "top": [{"gloss", "p"}, ...]}
                    | {"type": "fingerspell", "top": [{"text", "p"}, ...]}]"""
    norm = []
    for pos in positions:
        top = [t for t in pos.get("top", []) if (t.get("gloss") or t.get("text"))][:5]
        if not top:
            continue
        kind = "fingerspell" if pos.get("type") == "fingerspell" else "sign"
        norm.append({"type": kind, "top": [{"cand": t.get("gloss") or t.get("text"), "p": _clamp01(t.get("p"))} for t in top]})
    if not norm:
        return {"ok": False, "reason": "Aucun signe à traduire"}
    lines = []
    for i, pos in enumerate(norm, 1):
        cands = ", ".join(f"{c['cand']} ({c['p']:.2f})" for c in pos["top"])
        lines.append(f"{i}. [{pos['type']}] {cands}")
    user = (f"Conversation context (previous turns, may be empty): {context.strip()[:600] or '-'}\n\n"
            f"Recognized positions ({len(norm)}):\n" + "\n".join(lines))
    try:
        out = _call(SYS_ASL2EN, user, SCHEMA_ASL2EN)
    except RuntimeError as e:
        return {"ok": False, "reason": str(e)}

    readings = []
    for r in out.get("readings", [])[:3]:
        choices = list(r.get("choices", []))
        if len(choices) != len(norm):
            continue  # réponse incohérente : écartée
        p_reco, valid, used = 1.0, True, []
        for pos, ch in zip(norm, choices):
            if ch == "SKIP":
                used.append(None)
                continue
            match = next((c for c in pos["top"] if c["cand"] == ch), None)
            if match is None:
                valid = False  # candidat inventé : rejeté
                break
            p_reco *= max(match["p"], 1e-6)
            used.append(ch)
        if not valid or not r.get("english", "").strip():
            continue
        readings.append({"english": r["english"].strip(), "choices": used, "p_reco": p_reco,
                         "plausibility": _clamp01(r.get("plausibility")),
                         "skipped": sum(1 for u in used if u is None)})
    if not readings:
        return {"ok": False, "reason": "Réponse de Claude non conforme (candidats hors liste) : traduction par règles conservée"}
    # Classement relatif : géométrie de p_reco (par position) x plausibilité, normalisé.
    for r in readings:
        n = max(1, len(norm) - r["skipped"])
        r["score"] = math.exp(math.log(max(r["p_reco"], 1e-12)) / n) * r["plausibility"]
    tot = sum(r["score"] for r in readings) or 1.0
    for r in readings:
        r["p_rel"] = r["score"] / tot
    readings.sort(key=lambda r: -r["p_rel"])
    return {"ok": True, "readings": readings, "note": out.get("note", ""), "model": out["_model"],
            "positions": norm, "usage": out["_usage"]}


# =========================================================================== anglais -> ASL
SYS_EN2ASL = """You are the language layer of an ASL (American Sign Language) medical interpreter. A doctor's English sentence must be signed by an avatar that can ONLY perform the signs listed in the vocabulary below (each was recorded from a real signer). Anything else can only be fingerspelled letter by letter, or must be shown in writing.

Produce the best ASL rendering using only that vocabulary:
- ASL order: time signs first, topic before comment, WH-sign at the end of questions, negation after the predicate. Drop English articles, copula and auxiliaries.
- For a word not in the vocabulary, use (in this order of preference) an exact vocabulary sign with the same meaning (match "synonym"), a short combination or paraphrase of vocabulary signs that keeps the medical meaning (match "approximation"), fingerspelling (kind "fingerspell": letters A-Z only, for names, drugs, rare words), or "omit" only for words that carry no meaning in ASL. Never pick a sign whose meaning differs.
- Pronouns I/ME/YOU are pointing signs, not in the vocabulary: use kind "point" with gloss "IX-me" or "IX-you".
- Numbers, doses, dates and times: kind "write" (to be shown in writing), never guess a sign.
- "confidence" (0-1) = how well that item preserves the meaning of its source words.
- "back_translation" = a literal English reading of your whole sign sequence (what the patient will actually understand), so the doctor can spot any loss of meaning. "meaning_preserved" (0-1) = your estimate of how much of the doctor's meaning survives.
Use glosses exactly as written in the vocabulary (case-sensitive).

VOCABULARY (gloss: meaning):
"""

SCHEMA_EN2ASL = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "English word(s) this item renders"},
                    "kind": {"type": "string", "enum": ["sign", "fingerspell", "point", "write", "omit"]},
                    "gloss": {"type": "string", "description": "vocabulary gloss for kind=sign, IX-me/IX-you for point, else empty"},
                    "letters": {"type": "string", "description": "A-Z letters for kind=fingerspell, the text for kind=write, else empty"},
                    "match": {"type": "string", "enum": ["exact", "synonym", "approximation", "none"]},
                    "confidence": {"type": "number"},
                },
                "required": ["source", "kind", "gloss", "letters", "match", "confidence"],
                "additionalProperties": False,
            },
        },
        "back_translation": {"type": "string"},
        "meaning_preserved": {"type": "number"},
        "note": {"type": "string"},
    },
    "required": ["items", "back_translation", "meaning_preserved", "note"],
    "additionalProperties": False,
}

_SYS_EN2ASL_CACHE: dict[tuple, str] = {}


def _vocab_prompt(vocab: Iterable[str], label) -> str:
    key = tuple(sorted(vocab))
    if key not in _SYS_EN2ASL_CACHE:
        lines = [f"{g}: {label(g)}" if label(g).lower() != g.lower() else g for g in key]
        _SYS_EN2ASL_CACHE[key] = SYS_EN2ASL + "\n".join(lines)
    return _SYS_EN2ASL_CACHE[key]


def english_to_asl(text: str, vocab: Iterable[str], label=lambda g: g) -> dict:
    text = (text or "").strip()
    if not text:
        return {"ok": False, "reason": "Phrase vide"}
    vocab = set(vocab)
    try:
        out = _call(_vocab_prompt(vocab, label), f"Doctor's sentence: {text[:1000]}", SCHEMA_EN2ASL)
    except RuntimeError as e:
        return {"ok": False, "reason": str(e)}
    items, rejected = [], []
    for it in out.get("items", []):
        kind, g = it.get("kind"), (it.get("gloss") or "").strip()
        conf = _clamp01(it.get("confidence"))
        letters = it.get("letters", "")
        if kind == "sign" and g not in vocab:
            # signe inventé ou mal orthographié : rejeté -> épellation du mot source
            rejected.append(g)
            kind, letters, g, conf = "fingerspell", it.get("source", ""), "", min(conf, 0.5)
            it["match"] = "none"
        if kind == "fingerspell":
            letters = re.sub(r"[^A-Za-z]", "", letters).upper()
            if not letters:
                continue
        items.append({"source": it.get("source", ""), "kind": kind, "gloss": g if kind in ("sign", "point") else "",
                      "letters": letters if kind in ("fingerspell", "write") else "", "match": it.get("match", "none"),
                      "confidence": conf})
    return {"ok": True, "items": items, "back_translation": out.get("back_translation", ""),
            "meaning_preserved": _clamp01(out.get("meaning_preserved")), "note": out.get("note", ""),
            "rejected": rejected, "model": out["_model"], "usage": out["_usage"]}
